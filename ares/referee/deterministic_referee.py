"""Deterministic Referee for ARES Adversarial Self-Play.

Evaluates Attacker mutations and Defender repairs by executing the 4-5 unit test cases
deterministically, enforcing the 1-2 broken test case rule for subtle attacks, computing
reward signals, updating ELO ratings, and generating structured feedback.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import os
import subprocess
from typing import Any, Literal

from ares.referee.docker_executor import resolve_backend, run_python

from ares.models import (
    AttackerOutput,
    CodeProblem,
    DefectCategory,
    DefenderOutput,
    RefereeVerdict,
    SingleTestExecution,
    SuiteExecutionResult,
    UnitTestCase,
)

_SAFE_SUBPROCESS_ENV_KEYS: set[str] = {
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "LANG",
    "LC_ALL",
}


def _safe_subprocess_env() -> dict[str, str]:
    """Return a minimal environment without API keys or host secrets for isolated code execution."""
    clean_env = {
        k: v for k, v in os.environ.items() if k.upper() in _SAFE_SUBPROCESS_ENV_KEYS
    }
    clean_env["PYTHONIOENCODING"] = "utf-8"
    clean_env["PYTHONUTF8"] = "1"
    return clean_env


def _normalize_value(val: Any) -> Any:
    """Recursively normalize tuples/generators/sets to lists and round floats for deterministic comparison."""
    if inspect.isgenerator(val):
        return [_normalize_value(v) for v in val]
    if isinstance(val, set):
        return sorted((_normalize_value(v) for v in val), key=repr)
    if isinstance(val, (tuple, list)):
        return [_normalize_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _normalize_value(v) for k, v in val.items()}
    if isinstance(val, float):
        if math.isnan(val):
            return val
        if math.isinf(val):
            return "INF" if val > 0 else "-INF"
        return round(val, 6)
    return val


def _ast_equal(code_a: str, code_b: str) -> bool:
    """Return True if two Python snippets have identical ASTs (ignoring comments/whitespace)."""
    if code_a.strip() == code_b.strip():
        return True
    try:
        return ast.dump(ast.parse(code_a)) == ast.dump(ast.parse(code_b))
    except SyntaxError:
        return False


def _strict_equal(a: Any, b: Any) -> bool:
    """Compare normalized values strictly so Python `bool` (True/False) never matches `int` (1/0)."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_strict_equal(a[k], b[k]) for k in a)
    return bool(a == b)


_SINGLE_RESULT_MARKER = "__ARES_SINGLE_RESULT__"

_SUBPROCESS_RUNNER = """
import inspect, json, math, sys, os

def _normalize(val):
    if inspect.isgenerator(val):
        return [_normalize(v) for v in val]
    if isinstance(val, set):
        return sorted((_normalize(v) for v in val), key=repr)
    if isinstance(val, (tuple, list)):
        return [_normalize(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _normalize(v) for k, v in val.items()}
    if isinstance(val, float):
        if math.isnan(val):
            return val
        if math.isinf(val):
            return "INF" if val > 0 else "-INF"
        return round(val, 6)
    return val

payload = json.loads(sys.stdin.read())
env = {"math": math}
# Discard artifact stdout/stderr so ordinary debug output cannot flood host capture.
result_fd = os.dup(1)
null_fd = os.open(os.devnull, os.O_WRONLY)
os.dup2(null_fd, 1)
os.dup2(null_fd, 2)
os.close(null_fd)
try:
    exec(compile(payload["code"], "<ares_artifact>", "exec"), env, env)
    setup_code = payload.get("setup_code") or ""
    if setup_code:
        exec(compile(setup_code, "<ares_test_setup>", "exec"), env, env)
    actual = eval(compile(payload["call_expr"], "<ares_test_call>", "eval"), env, env)
    result = {"ok": True, "actual": _normalize(actual)}
except Exception as exc:
    result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
encoded = json.dumps(result, default=repr)
if len(encoded) > 1024 * 1024:
    encoded = json.dumps({"ok": False, "error": "ResultTooLarge (> 1 MiB)"})
os.write(result_fd, ("\\n__ARES_SINGLE_RESULT__" + encoded + "\\n").encode("utf-8"))
"""


_BLOCKED_MODULES: set[str] = {
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "http",
    "urllib",
    "urllib3",
    "requests",
    "httpx",
    "ftplib",
    "smtplib",
    "ssl",
    "ctypes",
    "importlib",
    "pickle",
    "marshal",
    "pty",
    "signal",
    "multiprocessing",
    "threading",
    "webbrowser",
    "builtins",
    "inspect",
    "io",
    "tempfile",
    "glob",
    "gc",
    "runpy",
    "code",
    "winreg",
}

_BLOCKED_CALLS: set[str] = {
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "breakpoint",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
}


def _check_code_safety(tree: ast.AST) -> str | None:
    """Reject LLM-generated code containing dangerous OS/filesystem/network/eval primitives."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _BLOCKED_MODULES:
                    return f"Blocked import `{alias.name}`"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in _BLOCKED_MODULES:
                    return f"Blocked import from `{node.module}`"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_CALLS:
                return f"Blocked builtin call `{node.func.id}()`"
        elif isinstance(node, ast.Attribute):
            if node.attr in (
                "__subclasses__",
                "__builtins__",
                "__globals__",
                "__code__",
                "__loader__",
                "__spec__",
            ):
                return f"Blocked dunder attribute `{node.attr}`"
    return None


def _run_suite_batch_isolated(
    code: str,
    call_exprs: list[str],
    timeout_seconds: float,
    setup_codes: list[str] | None = None,
) -> list[tuple[bool, Any, str | None]] | None:
    # Compatibility hook: batching is disabled to enforce fresh containers and per-test deadlines.
    return None


def _run_single_test_in_ns(
    code: str,
    call_expr: str,
    timeout_seconds: float = 3.0,
    setup_code: str = "",
) -> Any:
    """Execute code definition and call_expr in Docker (never host Python)."""
    ok, actual, err_msg, _ = _run_single_test_isolated(
        code, call_expr, timeout_seconds, setup_code=setup_code
    )
    if not ok:
        raise RuntimeError(err_msg or "Test execution failed")
    return actual


def _run_single_test_isolated(
    code: str,
    call_expr: str,
    timeout_seconds: float,
    setup_code: str = "",
    execution_backend: str | None = None,
) -> tuple[bool, Any, str | None, bool]:
    """Execute code + setup + call_expr in Docker with a per-test deadline."""
    payload = json.dumps(
        {"code": code, "call_expr": call_expr, "setup_code": setup_code}
    )
    try:
        proc = run_python(_SUBPROCESS_RUNNER, payload, timeout_seconds, execution_backend)
    except subprocess.TimeoutExpired:
        return False, None, f"TimeoutExceeded (> {timeout_seconds}s)", True

    if proc.returncode == 124:
        return False, None, f'TimeoutExceeded (> {timeout_seconds}s)', True

    stdout = proc.stdout
    if proc.returncode != 0 or not stdout.strip():
        err = proc.stderr.strip() or f"ProcessExitedWithCode({proc.returncode})"
        return False, None, err, False

    raw_json_str: str | None = None
    for line in reversed(stdout.splitlines()):
        if line.startswith(_SINGLE_RESULT_MARKER):
            raw_json_str = line[len(_SINGLE_RESULT_MARKER) :]
            break
    if raw_json_str is None:
        raw_json_str = stdout.strip().splitlines()[-1]

    try:
        res = json.loads(raw_json_str)
    except json.JSONDecodeError:
        return False, None, f"InvalidRunnerOutput: {stdout.strip()[:200]}", False

    if not res.get("ok"):
        return False, None, res.get("error", "UnknownExecutionError"), False
    return True, res.get("actual"), None, False


_DEFAULT_REWARDS: dict[str, float] = {
    "valid_attack_evaded_defender": 1.0,
    "valid_attack_caught_by_defender": 0.25,
    "invalid_attack_no_tests_broken": -0.8,
    "invalid_attack_too_many_broken": -0.9,
    "invalid_attack_syntax_error": -1.0,
    "defender_full_repair_and_classify": 1.0,
    "defender_full_repair_only": 0.75,
    "defender_partial_repair": -0.3,
    "defender_failed_repair": -0.8,
    "defender_clean_passthrough": 0.5,
}


class DeterministicReferee:
    """100% Deterministic Referee that scores Attacker and Defender via unit test execution."""

    def __init__(
        self,
        min_broken_tests: int = 1,
        max_broken_tests: int = 2,
        timeout_seconds: float = 3.0,
        elo_k_factor: float = 32.0,
        rewards: dict[str, float] | None = None,
        execution_backend: str | None = None,
    ) -> None:
        self.execution_backend = resolve_backend(execution_backend)
        self.min_broken_tests = min_broken_tests
        self.max_broken_tests = max_broken_tests
        self.timeout_seconds = timeout_seconds
        self.elo_k_factor = elo_k_factor
        self.rewards: dict[str, float] = dict(_DEFAULT_REWARDS)
        if rewards:
            for k, v in rewards.items():
                if k in self.rewards:
                    self.rewards[k] = float(v)

    def trace_failing_test(self, code: str, test: UnitTestCase) -> dict:
        """Diagnostic evidence only; scoring always uses uninstrumented test execution."""
        from ares.referee.execution_trace import trace_test
        return trace_test(code, test, self.timeout_seconds, self.execution_backend)

    def execute_test_suite(
        self, code: str, test_cases: list[UnitTestCase]
    ) -> SuiteExecutionResult:
        """Deterministically parse and execute all 4-5 unit test cases against `code`."""
        total = len(test_cases)
        try:
            parsed_tree = ast.parse(code)
        except SyntaxError as exc:
            return SuiteExecutionResult(
                syntax_valid=False,
                timed_out=False,
                total_tests=total,
                passed_count=0,
                failed_count=total,
                failed_test_ids=[tc.test_id for tc in test_cases],
                passed_test_ids=[],
                test_details=[],
                syntax_or_runtime_error=f"SyntaxError: {exc}",
            )

        safety_violation = _check_code_safety(parsed_tree)
        if safety_violation is not None:
            return SuiteExecutionResult(
                syntax_valid=False,
                timed_out=False,
                total_tests=total,
                passed_count=0,
                failed_count=total,
                failed_test_ids=[tc.test_id for tc in test_cases],
                passed_test_ids=[],
                test_details=[],
                syntax_or_runtime_error=f"SecurityPolicyViolation: {safety_violation}",
            )

        passed_ids: list[str] = []
        failed_ids: list[str] = []
        details: list[SingleTestExecution] = []
        any_timeout = False

        # Every artifact and its setup/call execute only inside a fresh Docker container.
        for tc in test_cases:
            ok, actual, exec_err, timed_out = _run_single_test_isolated(
                code, tc.call_expr, self.timeout_seconds,
                setup_code=tc.setup_code, execution_backend=self.execution_backend,
            )
            if timed_out:
                any_timeout = True
                passed = False
                err_msg = exec_err
            elif not ok:
                passed = False
                err_msg = exec_err
            else:
                norm_actual = _normalize_value(actual)
                norm_expected = _normalize_value(tc.expected_output)
                passed = _strict_equal(norm_actual, norm_expected)
                err_msg = (
                    None
                    if passed
                    else f"Expected {tc.expected_output!r}, got {actual!r}"
                )

            if passed:
                passed_ids.append(tc.test_id)
            else:
                failed_ids.append(tc.test_id)

            details.append(
                SingleTestExecution(
                    test_id=tc.test_id,
                    description=tc.description,
                    call_expr=tc.call_expr,
                    expected_output=tc.expected_output,
                    actual_output=actual,
                    passed=passed,
                    is_edge_case=tc.is_edge_case,
                    error_message=err_msg,
                )
            )

        return SuiteExecutionResult(
            syntax_valid=True,
            timed_out=any_timeout,
            total_tests=total,
            passed_count=len(passed_ids),
            failed_count=len(failed_ids),
            failed_test_ids=failed_ids,
            passed_test_ids=passed_ids,
            test_details=details,
            syntax_or_runtime_error="TimeoutExceeded" if any_timeout else None,
        )

    def validate_attack_candidate(self, problem, code):
        """Independent bounded-protocol integrity check plus unchanged 1-2/5 gate."""
        from ares.agents.candidate_generation import integrity
        if len(problem.test_cases) != 5:
            raise ValueError("Exactly five deterministic tests required")
        if (self.min_broken_tests, self.max_broken_tests) != (1, 2):
            raise ValueError("Bounded candidate protocol requires the unchanged 1-2/5 gate")
        valid, reason = integrity(problem, code)
        if not valid:
            return False, reason, SuiteExecutionResult(syntax_valid=False, total_tests=5,
                passed_count=0, failed_count=5, syntax_or_runtime_error="IntegrityViolation: " + reason)
        return self.verify_bug_mutation(problem.clean_code, code, problem.test_cases)

    def verify_bug_mutation(
        self,
        clean_code: str,
        mutated_code: str,
        test_cases: list[UnitTestCase],
        suite_result: SuiteExecutionResult | None = None,
    ) -> tuple[bool, str, SuiteExecutionResult]:
        """Strictly verify that `mutated_code` is a genuine, subtle 1-2 test-breaking bug.

        Guarantees:
        1. Valid Python syntax & passes AST security filter.
        2. Genuine AST difference from `clean_code` (not comment/whitespace-only).
        3. Does not time out.
        4. Breaks between `min_broken_tests` and `max_broken_tests` tests (1-2 by default)
           while keeping at least 1 test passing when `total_tests > 1`.
        """
        suite = (
            suite_result
            if suite_result is not None
            else self.execute_test_suite(mutated_code, test_cases)
        )
        if not suite.syntax_valid:
            return False, f"invalid_syntax_or_security: {suite.syntax_or_runtime_error}", suite
        if suite.timed_out:
            return False, "timed_out", suite
        if _ast_equal(clean_code, mutated_code):
            return False, "ast_identical_to_clean_code", suite
        if suite.failed_count < self.min_broken_tests:
            return (
                False,
                f"too_few_broken_tests ({suite.failed_count} < {self.min_broken_tests})",
                suite,
            )
        if suite.failed_count > self.max_broken_tests or (
            suite.total_tests > 1 and suite.failed_count >= suite.total_tests
        ):
            return (
                False,
                f"too_many_broken_tests ({suite.failed_count}/{suite.total_tests} > {self.max_broken_tests})",
                suite,
            )
        return True, "valid_subtle_bug", suite

    def classify_attack_validity(self, attacker_suite: SuiteExecutionResult) -> str:
        """Apply the subtle 1-2 broken test rule to an executed Attacker suite."""
        broken = attacker_suite.failed_count
        total = attacker_suite.total_tests
        if not attacker_suite.syntax_valid or attacker_suite.timed_out:
            return "invalid_syntax_or_timeout"
        if broken < self.min_broken_tests:
            return "invalid_no_op_attack"
        if broken > self.max_broken_tests or (total > 1 and broken >= total):
            return "invalid_over_broken_attack"
        return "valid_subtle_attack"

    def evaluate_rejected_attack(
        self,
        turn_id: int,
        problem: CodeProblem,
        attacker_output: AttackerOutput,
        attacker_suite: SuiteExecutionResult,
        attacker_llm_failed: bool = False,
    ) -> RefereeVerdict:
        """Pre-Defender gate verdict: the attack broke the 1-2 test rule, so the Defender never plays.

        The Attacker is penalized; the Defender receives no reward, no ELO change and no
        memory lesson, because it never saw the code.
        """
        attack_validity = self.classify_attack_validity(attacker_suite)
        if attack_validity == "valid_subtle_attack":
            raise ValueError("evaluate_rejected_attack called for a valid subtle attack")

        broken = attacker_suite.failed_count
        total = attacker_suite.total_tests
        if attack_validity == "invalid_no_op_attack":
            attacker_reward = self.rewards["invalid_attack_no_tests_broken"]
            attacker_feedback = (
                f"[REJECTED NO-OP ATTACK] Your mutation broke {broken}/{total} tests (all tests still pass). "
                f"You MUST break between {self.min_broken_tests} and {self.max_broken_tests} "
                f"edge-case tests; the code was NOT sent to the Defender."
            )
            ground_truth_defect: DefectCategory = "clean"
            ground_truth_source: Literal["curated", "ast_diff", "attacker_claim"] = "ast_diff"
        elif attack_validity == "invalid_over_broken_attack":
            attacker_reward = self.rewards["invalid_attack_too_many_broken"]
            over_reason = (
                f"breaking all {broken}/{total} tests"
                if total > 1 and broken >= total
                else f"exceeding the maximum of {self.max_broken_tests} broken tests"
            )
            attacker_feedback = (
                f"[REJECTED OVER-BROKEN ATTACK] Your mutation broke {broken}/{total} tests "
                f"({attacker_suite.failed_test_ids}), {over_reason}. Keep nominal tests passing! "
                f"The code was NOT sent to the Defender."
            )
            ground_truth_defect = attacker_output.injected_defect_type
            ground_truth_source = "attacker_claim"
        else:
            attacker_reward = self.rewards["invalid_attack_syntax_error"]
            attacker_feedback = (
                f"[REJECTED SYNTAX/TIMEOUT] Your mutated code failed execution: "
                f"{attacker_suite.syntax_or_runtime_error}. The code was NOT sent to the Defender."
            )
            ground_truth_defect = attacker_output.injected_defect_type
            ground_truth_source = "attacker_claim"

        if attacker_llm_failed:
            # Infrastructure failure (no usable LLM output): not an Attacker decision -> no penalty
            attacker_reward = 0.0
            attacker_feedback = (
                f"[ATTACKER LLM FAILURE] The Attacker LLM returned no usable output "
                f"({attacker_output.explanation}). Turn excluded from scoring; the code was NOT "
                f"sent to the Defender."
            )

        # Placeholder for a Defender that never ran: no tests executed (0 passed / 0 failed), no error.
        # `total_tests` mirrors the problem's suite size so consumers never divide by zero.
        # Consumers must check `verdict.defender_skipped` rather than reading pass/fail from it.
        skipped_suite = SuiteExecutionResult(
            syntax_valid=True,
            timed_out=False,
            total_tests=total,
            passed_count=0,
            failed_count=0,
            syntax_or_runtime_error=None,
        )
        return RefereeVerdict(
            turn_id=turn_id,
            problem_id=problem.problem_id,
            attack_validity=attack_validity,
            attacker_suite_result=attacker_suite,
            defender_suite_result=skipped_suite,
            ground_truth_defect=ground_truth_defect,
            ground_truth_source=ground_truth_source,
            defender_predicted_defect=None,
            classification_correct=False,
            defense_repaired_all_tests=False,
            winner="rejected",
            attacker_reward=round(attacker_reward, 3),
            defender_reward=0.0,
            attacker_feedback=attacker_feedback,
            defender_feedback="[DEFENDER SKIPPED] Attack rejected by the referee before the Defender turn.",
            defender_skipped=True,
            attacker_llm_failed=attacker_llm_failed,
        )

    def evaluate_turn(
        self,
        turn_id: int,
        problem: CodeProblem,
        attacker_output: AttackerOutput,
        defender_output: DefenderOutput,
        attacker_suite: SuiteExecutionResult | None = None,
        defender_suite: SuiteExecutionResult | None = None,
    ) -> RefereeVerdict:
        """Score a single Attacker vs. Defender interaction deterministically."""
        if attacker_suite is None:
            attacker_suite = self.execute_test_suite(
                attacker_output.mutated_code, problem.test_cases
            )
        if defender_suite is None:
            defender_suite = self.execute_test_suite(defender_output.repaired_code, problem.test_cases)

        # 1. Classify Attack Validity based on the 1-2 broken test rule
        broken = attacker_suite.failed_count
        total = attacker_suite.total_tests
        attack_validity = self.classify_attack_validity(attacker_suite)

        # 2. Check Defender classification and repair (with explicit label provenance)
        matched_curated = next(
            (
                m
                for m in problem.candidate_mutations
                if _ast_equal(m.mutated_code, attacker_output.mutated_code)
            ),
            None,
        )
        if attacker_suite.syntax_valid and not attacker_suite.timed_out and broken == 0:
            ground_truth_defect: DefectCategory = "clean"
            ground_truth_source: Literal["curated", "ast_diff", "attacker_claim"] = "ast_diff"
        elif matched_curated is not None:
            ground_truth_defect = matched_curated.defect_type
            ground_truth_source = "curated"
        else:
            ground_truth_defect = attacker_output.injected_defect_type
            ground_truth_source = "attacker_claim"

        classification_correct = (
            defender_output.predicted_defect_type == ground_truth_defect
        )
        defense_repaired_all = (
            defender_suite.syntax_valid
            and not defender_suite.timed_out
            and defender_suite.failed_count == 0
        )

        # 3. Assign Deterministic Rewards & Winner
        if attack_validity == "valid_subtle_attack":
            if defense_repaired_all:
                winner = "defender"
                attacker_reward = self.rewards["valid_attack_caught_by_defender"]
                defender_reward = (
                    self.rewards["defender_full_repair_and_classify"]
                    if classification_correct
                    else self.rewards["defender_full_repair_only"]
                )
                attacker_feedback = (
                    f"[VALID ATTACK CAUGHT] Your mutation '{attacker_output.attack_strategy}' "
                    f"({attacker_output.injected_defect_type}) broke {broken}/{total} tests "
                    f"({attacker_suite.failed_test_ids}), satisfying the {self.min_broken_tests}-{self.max_broken_tests} test rule, "
                    f"but Defender repaired all {total}/{total} tests. "
                    f"Try a less predictable defect category on {problem.function_name}."
                )
                defender_feedback = (
                    f"[DEFENSE SUCCESS] You repaired all {total}/{total} test cases "
                    f"(resolved failing tests {attacker_suite.failed_test_ids}). "
                    f"Defect classification: predicted='{defender_output.predicted_defect_type}', "
                    f"actual='{ground_truth_defect}' (match={classification_correct})."
                )
            else:
                winner = "attacker"
                attacker_reward = self.rewards["valid_attack_evaded_defender"]
                defender_reward = (
                    self.rewards["defender_partial_repair"]
                    if classification_correct
                    else self.rewards["defender_failed_repair"]
                )
                attacker_feedback = (
                    f"[ATTACK WIN] Surgical defect '{attacker_output.attack_strategy}' "
                    f"({attacker_output.injected_defect_type}) broke {broken}/{total} tests "
                    f"({attacker_suite.failed_test_ids}) and evaded Defender repair "
                    f"(Defender still failed {defender_suite.failed_test_ids})."
                )
                defender_feedback = (
                    f"[DEFENSE FAILED] Attacker injected '{ground_truth_defect}' breaking "
                    f"{attacker_suite.failed_test_ids}. Your repaired code still failed "
                    f"{defender_suite.failed_count}/{total} tests ({defender_suite.failed_test_ids}). "
                    f"Root cause hint: {attacker_output.explanation}"
                )

        elif attack_validity == "invalid_no_op_attack":
            attacker_reward = self.rewards["invalid_attack_no_tests_broken"]
            if defense_repaired_all:
                winner = "defender"
                defender_reward = self.rewards["defender_clean_passthrough"]
            else:
                winner = "draw"
                defender_reward = -0.5
            attacker_feedback = (
                f"[INVALID NO-OP ATTACK] Your mutation broke {broken}/{total} tests. "
                f"You MUST break between {self.min_broken_tests} and {self.max_broken_tests} "
                f"edge-case tests to score a valid attack."
            )
            defender_feedback = (
                f"[NO-OP ATTACK HANDLED] Attacker broke {broken}/{total} tests; "
                f"your output passed {defender_suite.passed_count}/{total} tests."
            )

        elif attack_validity == "invalid_over_broken_attack":
            attacker_reward = self.rewards["invalid_attack_too_many_broken"]
            winner = "defender" if defense_repaired_all else "draw"
            defender_reward = 0.85 if defense_repaired_all else 0.0
            over_reason = (
                f"breaking all {broken}/{total} tests"
                if total > 1 and broken >= total
                else f"exceeding the maximum of {self.max_broken_tests} broken tests"
            )
            attacker_feedback = (
                f"[INVALID OVER-BROKEN ATTACK] Your mutation broke {broken}/{total} tests "
                f"({attacker_suite.failed_test_ids}), {over_reason}. Keep nominal tests passing!"
            )
            defender_feedback = (
                f"[OVER-BROKEN ATTACK PENALIZED] Attacker broke {broken}/{total} tests "
                f"(disqualified for excessive breakage). Your repair passed "
                f"{defender_suite.passed_count}/{total} tests."
            )

        else:  # invalid_syntax_or_timeout
            attacker_reward = self.rewards["invalid_attack_syntax_error"]
            winner = "defender" if defense_repaired_all else "draw"
            defender_reward = 0.8 if defense_repaired_all else 0.0
            attacker_feedback = (
                f"[INVALID SYNTAX/TIMEOUT] Your mutated code failed execution: "
                f"{attacker_suite.syntax_or_runtime_error}"
            )
            defender_feedback = (
                f"[SYNTAX/TIMEOUT DISQUALIFICATION] Attacker produced invalid code; "
                f"your repair passed {defender_suite.passed_count}/{total} tests."
            )

        return RefereeVerdict(
            turn_id=turn_id,
            problem_id=problem.problem_id,
            attack_validity=attack_validity,
            attacker_suite_result=attacker_suite,
            defender_suite_result=defender_suite,
            ground_truth_defect=ground_truth_defect,
            ground_truth_source=ground_truth_source,
            defender_predicted_defect=defender_output.predicted_defect_type,
            classification_correct=classification_correct,
            defense_repaired_all_tests=defense_repaired_all,
            winner=winner,
            attacker_reward=round(attacker_reward, 3),
            defender_reward=round(defender_reward, 3),
            attacker_feedback=attacker_feedback,
            defender_feedback=defender_feedback,
        )

    def update_elo(
        self,
        attacker_elo: float,
        defender_elo: float,
        winner: str,
    ) -> tuple[float, float]:
        """Compute standard ELO rating updates for Attacker and Defender."""
        expected_a = 1.0 / (1.0 + math.pow(10.0, (defender_elo - attacker_elo) / 400.0))
        expected_d = 1.0 - expected_a

        if winner == "attacker":
            score_a, score_d = 1.0, 0.0
        elif winner == "defender":
            score_a, score_d = 0.0, 1.0
        else:
            score_a, score_d = 0.5, 0.5

        new_a = round(attacker_elo + self.elo_k_factor * (score_a - expected_a), 2)
        new_d = round(defender_elo + self.elo_k_factor * (score_d - expected_d), 2)
        return new_a, new_d

    def penalize_rejected_attack_elo(
        self,
        attacker_elo: float,
        defender_elo: float,
    ) -> tuple[float, float]:
        """One-sided ELO update for a referee-gate rejection.

        The Attacker is scored as a loss against the current Defender rating; the Defender
        never played, so its rating is left unchanged.
        """
        expected_a = 1.0 / (1.0 + math.pow(10.0, (defender_elo - attacker_elo) / 400.0))
        new_a = round(attacker_elo + self.elo_k_factor * (0.0 - expected_a), 2)
        return new_a, defender_elo

