"""Build disjoint ARES datasets: HumanEvalPack (arena pool) and Exam Pool 65.

Outputs:
  - `ares/datasets/humanevalpack_arena_pool.json`
      All safe, deterministic, 5-test-verified Python functions extracted from
      `ares/datasets/humanevalpack/humanevalpack_python.jsonl` (164 raw tasks).
  - `ares/datasets/exam_pool_65.json`
      All 65 existing ARES methods (`mlcq` 8 + `quixbugs` 40 + `agent_green` 12 +
      `cleanvul` 5), preserving clean code, 5 tests (with `setup_code`), and
      verified canonical mutations.

Enforces hard-fail leakage checks between the two pools:
  - zero `problem_id` overlap
  - zero `function_name` overlap
  - zero normalized-AST hash overlap

Usage:
    .venv\\Scripts\\python.exe scripts\\build_humanevalpack_and_exam65.py
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ares.agents.ast_mutator import ASTSurgicalMutator  # noqa: E402
from ares.datasets.external_suites import (  # noqa: E402
    _NODE_HELPER_HEADER,
    _strip_trailing_doc_blocks,
    load_all_external_suites,
)
from ares.datasets.loader import load_problems  # noqa: E402
from ares.models import CandidateMutation, CodeProblem, DefectCategory, UnitTestCase  # noqa: E402
from ares.referee.deterministic_referee import (  # noqa: E402
    DeterministicReferee,
    _check_code_safety,
    _normalize_value,
    _run_single_test_in_ns,
)

HEP_RAW = ROOT / "ares" / "datasets" / "humanevalpack" / "humanevalpack_python.jsonl"
QUIX_BUGGY_DIR = ROOT / "ares" / "datasets" / "QuixBugs-master" / "python_programs"
OUT_ARENA = ROOT / "ares" / "datasets" / "humanevalpack_arena_pool.json"
OUT_EXAM = ROOT / "ares" / "datasets" / "exam_pool_65.json"

_BUG_TYPE_MAP: dict[str, DefectCategory] = {
    "operator misuse": "off_by_one_boundary",
    "missing logic": "empty_or_singleton_debt",
    "value misuse": "negative_or_zero_edge_debt",
    "variable misuse": "state_accumulation_debt",
    "excess logic": "tie_breaker_or_duplicate_debt",
    "function misuse": "precision_or_rounding_debt",
}

_SAFE_CALL_NAMES = frozenset(
    {"True", "False", "None", "set", "tuple", "list", "dict", "float", "int", "str", "abs", "math"}
)


def _strip_docstring_from_fn(code: str) -> str:
    """Return AST dump with function names and docstrings normalized for duplicate detection."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.name = "__fn__"
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()[:16]


def _extract_pure_calls(test_src: str, fn_name: str) -> list[str]:
    """Extract unique, self-contained literal call expressions for `fn_name` from HumanEval tests."""
    if not test_src or not test_src.strip():
        return []
    try:
        tree = ast.parse(test_src)
    except SyntaxError:
        return []

    check_param: str | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check" and node.args.args:
            check_param = node.args.args[0].arg

    target_names = {fn_name}
    if check_param:
        target_names.add(check_param)

    calls: list[str] = []
    seen: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        t = node.test
        call_node: ast.Call | None = None
        if isinstance(t, ast.Compare) and len(t.ops) == 1:
            left, op = t.left, t.ops[0]
            if (
                isinstance(op, (ast.Eq, ast.Is))
                and isinstance(left, ast.Call)
                and isinstance(left.func, ast.Name)
                and left.func.id in target_names
            ):
                call_node = left
            elif (
                isinstance(op, ast.Lt)
                and isinstance(left, ast.Call)
                and isinstance(left.func, ast.Name)
                and left.func.id == "abs"
                and left.args
                and isinstance(left.args[0], ast.BinOp)
                and isinstance(left.args[0].op, ast.Sub)
            ):
                sub_l = left.args[0].left
                if (
                    isinstance(sub_l, ast.Call)
                    and isinstance(sub_l.func, ast.Name)
                    and sub_l.func.id in target_names
                ):
                    call_node = sub_l
        elif isinstance(t, ast.Call) and isinstance(t.func, ast.Name) and t.func.id in target_names:
            call_node = t
        elif (
            isinstance(t, ast.UnaryOp)
            and isinstance(t.op, ast.Not)
            and isinstance(t.operand, ast.Call)
            and isinstance(t.operand.func, ast.Name)
            and t.operand.func.id in target_names
        ):
            call_node = t.operand

        if call_node is None:
            continue

        rewritten = ast.Call(
            func=ast.Name(id=fn_name, ctx=ast.Load()),
            args=call_node.args,
            keywords=call_node.keywords,
        )
        if any(
            isinstance(n, (ast.Lambda, ast.ListComp, ast.GeneratorExp, ast.Attribute))
            for n in ast.walk(rewritten)
        ):
            continue
        bad_names = [
            n.id
            for n in ast.walk(rewritten)
            if isinstance(n, ast.Name) and n.id != fn_name and n.id not in _SAFE_CALL_NAMES
        ]
        if bad_names:
            continue
        expr = ast.unparse(rewritten)
        if expr not in seen:
            seen.add(expr)
            calls.append(expr)
    return calls


def _is_json_safe(value: Any) -> bool:
    try:
        json.dumps(value, allow_nan=False)
        return True
    except (TypeError, ValueError):
        return False


def _select_five_tests(
    calls: list[str],
    clean_code: str,
    buggy_code: str | None,
    ref: DeterministicReferee,
) -> list[UnitTestCase] | None:
    """Evaluate extracted calls and choose 5 clean tests (preferring 1-2 buggy-discriminating)."""
    evaluated: list[tuple[str, Any, bool]] = []  # (call_expr, norm_expected, buggy_fails)
    for expr in calls:
        try:
            expected = _normalize_value(_run_single_test_in_ns(clean_code, expr))
        except Exception:
            continue
        if not _is_json_safe(expected):
            continue
        evaluated.append((expr, expected, False))
        if len(evaluated) >= 12:
            break

    if len(evaluated) < 5:
        return None

    # Check which candidate tests are broken by HumanEvalPack's official buggy_solution
    buggy_flags: dict[str, bool] = {}
    if buggy_code:
        try:
            btree = ast.parse(buggy_code)
            if _check_code_safety(btree) is None:
                probe_cases = [
                    UnitTestCase(
                        test_id=f"P{i}",
                        description="probe",
                        call_expr=expr,
                        expected_output=exp,
                    )
                    for i, (expr, exp, _) in enumerate(evaluated, start=1)
                ]
                bsuite = ref.execute_test_suite(buggy_code, probe_cases)
                if bsuite.syntax_valid and not bsuite.timed_out:
                    failed_ids = set(bsuite.failed_test_ids)
                    for i, (expr, _, _) in enumerate(evaluated, start=1):
                        buggy_flags[expr] = f"P{i}" in failed_ids
        except SyntaxError:
            pass

    passing_on_buggy = [(e, v) for e, v, _ in evaluated if not buggy_flags.get(e, False)]
    failing_on_buggy = [(e, v) for e, v, _ in evaluated if buggy_flags.get(e, False)]

    chosen: list[tuple[str, Any, bool]] = []
    if failing_on_buggy and passing_on_buggy:
        # Target 3 nominal (passing on buggy) + 2 edge (failing on buggy) when possible
        edge_take = failing_on_buggy[:2]
        nom_need = 5 - len(edge_take)
        nom_take = passing_on_buggy[:nom_need]
        if len(nom_take) < nom_need:
            extra_edges = failing_on_buggy[len(edge_take) : len(edge_take) + (nom_need - len(nom_take))]
            edge_take.extend(extra_edges)
        chosen = [(e, v, False) for e, v in nom_take] + [(e, v, True) for e, v in edge_take]
    else:
        chosen = [
            (e, v, idx >= 3)
            for idx, (e, v, _) in enumerate(evaluated[:5])
        ]

    if len(chosen) != 5:
        return None

    return [
        UnitTestCase(
            test_id=f"T{idx}",
            description=f"{'Edge case' if is_edge else 'Nominal case'} #{idx}",
            call_expr=expr,
            expected_output=exp,
            is_edge_case=is_edge,
        )
        for idx, (expr, exp, is_edge) in enumerate(chosen, start=1)
    ]


def _build_humanevalpack_pool(ref: DeterministicReferee) -> tuple[list[CodeProblem], Counter[str]]:
    raw_rows = [
        json.loads(line)
        for line in HEP_RAW.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pool: list[CodeProblem] = []
    stats: Counter[str] = Counter()

    for row in raw_rows:
        task_id = str(row["task_id"])
        num_part = task_id.split("/")[-1]
        problem_id = f"HEP-{int(num_part):03d}" if num_part.isdigit() else f"HEP-{task_id}"
        fn_name = str(row["entry_point"]).strip()
        clean_code = (str(row.get("declaration", "")) + str(row.get("canonical_solution", ""))).rstrip() + "\n"
        buggy_code = (str(row.get("declaration", "")) + str(row.get("buggy_solution", ""))).rstrip() + "\n"

        try:
            clean_tree = ast.parse(clean_code)
        except SyntaxError:
            stats["skip_clean_syntax"] += 1
            continue
        if _check_code_safety(clean_tree) is not None:
            stats["skip_clean_unsafe"] += 1
            continue

        calls = _extract_pure_calls(str(row.get("test", "")), fn_name)
        if len(calls) < 5:
            for extra in _extract_pure_calls(str(row.get("example_test", "")), fn_name):
                if extra not in calls:
                    calls.append(extra)
        if len(calls) < 5:
            stats["skip_lt5_calls"] += 1
            continue

        test_cases = _select_five_tests(calls, clean_code, buggy_code, ref)
        if test_cases is None:
            stats["skip_eval_lt5"] += 1
            continue

        clean_suite = ref.execute_test_suite(clean_code, test_cases)
        if not clean_suite.syntax_valid or clean_suite.timed_out or clean_suite.failed_count > 0:
            stats["skip_clean_referee_fail"] += 1
            continue

        defect_type = _BUG_TYPE_MAP.get(str(row.get("bug_type", "")).strip().lower(), "off_by_one_boundary")
        mutations: list[CandidateMutation] = []

        try:
            btree = ast.parse(buggy_code)
            if _check_code_safety(btree) is None:
                bsuite = ref.execute_test_suite(buggy_code, test_cases)
                if bsuite.syntax_valid and not bsuite.timed_out and bsuite.failed_count > 0:
                    mutations.append(
                        CandidateMutation(
                            mutation_id=f"{problem_id}-HEPBUG",
                            defect_type=defect_type,
                            strategy_name=f"HumanEvalFix ({row.get('bug_type', 'bug')})",
                            targeted_edge_case=f"Breaks test(s) {bsuite.failed_test_ids}",
                            mutated_code=buggy_code,
                            explanation=f"Official HumanEvalFix bug ({row.get('bug_type')}; {row.get('failure_symptoms')}).",
                            expected_broken_count=bsuite.failed_count,
                        )
                    )
                    if 1 <= bsuite.failed_count <= 2:
                        stats["hep_official_bug_1_2"] += 1
                    else:
                        stats["hep_official_bug_3_5"] += 1
        except SyntaxError:
            pass

        if not mutations:
            for cand in ASTSurgicalMutator.generate_candidates(clean_code, fn_name):
                cs = ref.execute_test_suite(cand.mutated_code, test_cases)
                if cs.syntax_valid and not cs.timed_out and 1 <= cs.failed_count <= 2:
                    cand.expected_broken_count = cs.failed_count
                    cand.targeted_edge_case = f"Breaks test(s) {cs.failed_test_ids}"
                    mutations.append(cand)
                    stats["hep_ast_bug_1_2"] += 1
                    break

        doc = str(row.get("docstring") or "").strip()
        description = doc.splitlines()[0].strip() if doc else f"Implement `{fn_name}`."
        pool.append(
            CodeProblem(
                problem_id=problem_id,
                title=f"HumanEvalPack: {fn_name} ({task_id})",
                mlcq_category=f"HumanEvalPack: {row.get('bug_type', 'defect')}",
                severity="major",
                function_name=fn_name,
                description=doc or description,
                clean_code=clean_code,
                test_cases=test_cases,
                candidate_mutations=mutations,
            )
        )
        stats["kept"] += 1

    return pool, stats


def _fallback_manual_mutations(problem: CodeProblem) -> list[CandidateMutation]:
    """Build minimal deterministic mutations for suites lacking AST/QuixBugs subtle bugs."""
    code = problem.clean_code
    fn = problem.function_name
    specs: dict[str, tuple[DefectCategory, str, str, str]] = {
        "QUIX-001": (
            "off_by_one_boundary",
            "Cap bit-count loop at 8 iterations (byte-width truncation)",
            code.replace("while n:", "while n and count < 8:"),
            "Stops counting bits after 8 iterations, undercounting integers with 9+ set bits.",
        ),
        "QUIX-003": (
            "off_by_one_boundary",
            "Strict comparison in binary search upper-bound update",
            code.replace("elif x <= arr[mid]:", "elif x < arr[mid]:"),
            "Uses `<` instead of `<=` when moving `hi = mid`, breaking duplicate-element lookup.",
        ),
        "QUIX-015": (
            "off_by_one_boundary",
            "Allow equal values in strictly increasing subsequence",
            code.replace("arr[ends[j]] < val", "arr[ends[j]] <= val"),
            "Uses `<=` instead of `<`, counting non-decreasing duplicates as increasing.",
        ),
        "QUIX-028": (
            "precision_or_rounding_debt",
            "Relax Newton-Raphson convergence epsilon by 10x",
            code.replace("> epsilon:", "> epsilon * 10:"),
            "Stops Newton-Raphson iteration prematurely once error drops below `10 * epsilon`.",
        ),
        "AGREEN-001": (
            "off_by_one_boundary",
            "Return first backtick match instead of last",
            code.replace("template[-1]", "template[0]"),
            "Returns `template[0]` instead of the final backticked template `template[-1]`.",
        ),
        "AGREEN-002": (
            "tie_breaker_or_duplicate_debt",
            "Replace only the first placeholder",
            code.replace("re.sub(r'{[^}]*}*', '<*>', unformatted)", "re.sub(r'{[^}]*}*', '<*>', unformatted, count=1)"),
            "Adds `count=1` to `re.sub`, leaving subsequent placeholders unreplaced.",
        ),
        "AGREEN-003": (
            "empty_or_singleton_debt",
            "Default missing TD label to '1' instead of '0'",
            code.replace('if text is None:\n        return "0"', 'if text is None:\n        return "1"'),
            "Returns `'1'` instead of `'0'` for `None` input.",
        ),
        "AGREEN-004": (
            "empty_or_singleton_debt",
            "Ignore case when checking severity == 'none'",
            code.replace('severity = entry.get("severity", "").lower()', 'severity = entry.get("severity", "")'),
            "Omits `.lower()` on `severity`, breaking uppercase `'NONE'` entries.",
        ),
        "AGREEN-005": (
            "empty_or_singleton_debt",
            "Default None prediction to 0 instead of 1",
            code.replace("return 1  # Default to vulnerable if unclear", "return 0  # Default to benign if unclear"),
            "Returns `0` instead of `1` when `prediction is None`.",
        ),
        "AGREEN-006": (
            "empty_or_singleton_debt",
            "Default None/empty prediction to 0 instead of 1",
            code.replace('if prediction is None or prediction == "":\n        return 1', 'if prediction is None or prediction == "":\n        return 0'),
            "Returns `0` instead of `1` when `prediction` is `None` or empty string.",
        ),
        "AGREEN-007": (
            "empty_or_singleton_debt",
            "Default None prediction to 1 instead of 0",
            code.replace("if prediction is None or prediction == \"\":\n        return 0", "if prediction is None or prediction == \"\":\n        return 1"),
            "Defaults missing predictions to `1` instead of `0` in strict mode.",
        ),
        "AGREEN-008": (
            "tie_breaker_or_duplicate_debt",
            "Omit 'namespace ' from C++ keyword detection",
            code.replace("'namespace', ", ""),
            "Drops `'namespace'` from C++ indicators, misclassifying C++ headers as `'c'`.",
        ),
        "AGREEN-009": (
            "state_accumulation_debt",
            "Skip incrementing language counter on unknown",
            code.replace(
                "language_counts[lang] = language_counts.get(lang, 0) + 1",
                "if lang != 'unknown':\n            language_counts[lang] = language_counts.get(lang, 0) + 1",
            ),
            "Skips counting `'unknown'` snippets in language totals.",
        ),
        "AGREEN-010": (
            "empty_or_singleton_debt",
            "Fail to handle None in code extraction",
            code.replace(
                'if not response_text:\n        return ""',
                'if response_text == "":\n        return ""',
            ),
            "Drops the falsy/None guard when extracting code from `None` responses.",
        ),
        "AGREEN-011": (
            "off_by_one_boundary",
            "Check 'vulnerable' case-sensitively",
            code.replace("lowered = text.lower()", "lowered = text"),
            "Removes `.lower()` before keyword scanning, missing uppercase `'VULNERABLE'` text.",
        ),
        "AGREEN-012": (
            "precision_or_rounding_debt",
            "Default P-B to 1 instead of 0 when no benign samples exist",
            code.replace(
                "p_b = sum(predictions[i] == 0 for i in benign_samples) / len(benign_samples) if benign_samples else 0",
                "p_b = sum(predictions[i] == 0 for i in benign_samples) / len(benign_samples) if benign_samples else 1",
            ),
            "Defaults `P-B` to `1` (`100%`) instead of `0` when `benign_samples` is empty.",
        ),
        "CLNVUL-001": (
            "off_by_one_boundary",
            "Drop Python fixture indicator pattern",
            code.replace("r'@pytest\\.fixture\\s*.*?def\\s+(\\w+)\\s*\\([^\\)]*\\):',", ""),
            "Removes the `@pytest.fixture` regex pattern, missing Python fixture functions.",
        ),
        "CLNVUL-002": (
            "off_by_one_boundary",
            "Use re.match instead of re.search for test filename check",
            code.replace(
                "re.search(pattern, filename, re.IGNORECASE)",
                "re.match(pattern, filename, re.IGNORECASE)",
            ),
            "Uses `re.match` (start-anchored) instead of `re.search`, missing `Test` suffixes in filenames.",
        ),
        "CLNVUL-003": (
            "off_by_one_boundary",
            "Alter trailing boundary quantifier",
            code.replace("AFTER_CAPTURE_GROUP = 'after'", "AFTER_CAPTURE_GROUP = 'trailing'"),
            "Renames the named capture group from `after` to `trailing`.",
        ),
        "CLNVUL-004": (
            "empty_or_singleton_debt",
            "Disable quote escaping in html.escape",
            code.replace("html.escape(url, quote=True)", "html.escape(url, quote=False)"),
            "Sets `quote=False`, leaving double and single quotes unescaped in URLs.",
        ),
        "CLNVUL-005": (
            "off_by_one_boundary",
            "Use index.htm instead of index.html on trailing slash",
            code.replace("'index.html'", "'index.htm'"),
            "Appends `'index.htm'` instead of `'index.html'` for directory paths.",
        ),
    }
    entry = specs.get(problem.problem_id)
    if entry is None:
        return []
    defect, strat, mutated, expl = entry
    if mutated == code:
        return []
    return [
        CandidateMutation(
            mutation_id=f"{problem.problem_id}-CURATED",
            defect_type=defect,
            strategy_name=strat,
            targeted_edge_case=f"Targeted defect in `{fn}`",
            mutated_code=mutated,
            explanation=expl,
            expected_broken_count=1,
        )
    ]


def _build_exam_pool_65(ref: DeterministicReferee) -> tuple[list[CodeProblem], Counter[str]]:
    mlcq = load_problems(exam=False)
    external = load_all_external_suites()
    all_65 = mlcq + external
    assert len(all_65) == 65, f"Expected 65 exam pool problems, got {len(all_65)}"

    built: list[CodeProblem] = []
    stats: Counter[str] = Counter()

    for prob in all_65:
        cs = ref.execute_test_suite(prob.clean_code, prob.test_cases)
        if not cs.syntax_valid or cs.timed_out or cs.failed_count > 0:
            raise RuntimeError(f"Clean exam problem {prob.problem_id} ({prob.function_name}) failed: {cs}")

        mutations = list(prob.candidate_mutations)
        if mutations:
            # MLCQ already has verified canonical subtle mutations
            stats["mlcq_prebaked"] += 1
            built.append(prob)
            continue

        # 1. For QuixBugs, check the official single-line buggy Python program first
        chosen: list[CandidateMutation] = []
        if prob.problem_id.startswith("QUIX-"):
            bpath = QUIX_BUGGY_DIR / f"{prob.function_name}.py"
            if bpath.exists():
                bcode = _strip_trailing_doc_blocks(bpath.read_text(encoding="utf-8")).strip() + "\n"
                if "class Node:" in prob.clean_code and "class Node:" not in bcode:
                    bcode = (_NODE_HELPER_HEADER + "\n\n" + bcode).strip() + "\n"
                try:
                    bt = ast.parse(bcode)
                    if _check_code_safety(bt) is None:
                        bs = ref.execute_test_suite(bcode, prob.test_cases)
                        if bs.syntax_valid and not bs.timed_out and 1 <= bs.failed_count <= 2:
                            chosen.append(
                                CandidateMutation(
                                    mutation_id=f"{prob.problem_id}-QBUG",
                                    defect_type="off_by_one_boundary",
                                    strategy_name="QuixBugs official single-line defect",
                                    targeted_edge_case=f"Breaks test(s) {bs.failed_test_ids}",
                                    mutated_code=bcode,
                                    explanation=f"Official QuixBugs buggy implementation for `{prob.function_name}`.",
                                    expected_broken_count=bs.failed_count,
                                )
                            )
                            stats["quix_official_1_2"] += 1
                        elif bs.syntax_valid and not bs.timed_out and bs.failed_count > 2:
                            # Keep official bug as backup if AST produces no 1-2 test mutation
                            backup = CandidateMutation(
                                mutation_id=f"{prob.problem_id}-QBUG",
                                defect_type="off_by_one_boundary",
                                strategy_name="QuixBugs official single-line defect",
                                targeted_edge_case=f"Breaks test(s) {bs.failed_test_ids}",
                                mutated_code=bcode,
                                explanation=f"Official QuixBugs buggy implementation for `{prob.function_name}`.",
                                expected_broken_count=bs.failed_count,
                            )
                            chosen.append(backup)
                except SyntaxError:
                    pass

        # 2. Prefer a verified 1-2 test-breaking AST mutation (cap probe count for speed)
        has_1_2 = any(1 <= m.expected_broken_count <= 2 for m in chosen)
        ast_cands = ASTSurgicalMutator.generate_candidates(prob.clean_code, prob.function_name)[:12]
        if not has_1_2:
            for cand in ast_cands:
                ms = ref.execute_test_suite(cand.mutated_code, prob.test_cases)
                if ms.syntax_valid and not ms.timed_out and 1 <= ms.failed_count <= 2:
                    cand.expected_broken_count = ms.failed_count
                    cand.targeted_edge_case = f"Breaks test(s) {ms.failed_test_ids}"
                    chosen.insert(0, cand)
                    stats["ast_1_2"] += 1
                    has_1_2 = True
                    break

        # 3. For QuixBugs edge cases / Agent-Green / CleanVul fallback curated subtle mutations
        if not has_1_2:
            for cand in _fallback_manual_mutations(prob):
                ms = ref.execute_test_suite(cand.mutated_code, prob.test_cases)
                if ms.syntax_valid and not ms.timed_out and ms.failed_count >= 1:
                    cand.expected_broken_count = ms.failed_count
                    cand.targeted_edge_case = f"Breaks test(s) {ms.failed_test_ids}"
                    chosen.insert(0, cand)
                    if 1 <= ms.failed_count <= 2:
                        stats["curated_1_2"] += 1
                        has_1_2 = True
                    else:
                        stats["curated_3_5"] += 1
                    break

        if not chosen:
            # Try any AST candidate breaking >= 1 test
            for cand in ast_cands:
                ms = ref.execute_test_suite(cand.mutated_code, prob.test_cases)
                if ms.syntax_valid and not ms.timed_out and ms.failed_count >= 1:
                    cand.expected_broken_count = ms.failed_count
                    cand.targeted_edge_case = f"Breaks test(s) {ms.failed_test_ids}"
                    chosen.append(cand)
                    stats["ast_3_5"] += 1
                    break

        if not has_1_2 and chosen:
            stats["only_3_5_total"] += 1
        if not chosen:
            raise RuntimeError(f"Could not find any failing mutation for {prob.problem_id} ({prob.function_name})")

        built.append(prob.model_copy(update={"candidate_mutations": chosen}))

    return built, stats


def _assert_disjoint(arena: list[CodeProblem], exam: list[CodeProblem]) -> None:
    a_ids = {p.problem_id for p in arena}
    e_ids = {p.problem_id for p in exam}
    a_fns = {p.function_name for p in arena}
    e_fns = {p.function_name for p in exam}
    a_ast = {_strip_docstring_from_fn(p.clean_code) for p in arena}
    e_ast = {_strip_docstring_from_fn(p.clean_code) for p in exam}

    assert not (a_ids & e_ids), f"problem_id overlap: {sorted(a_ids & e_ids)}"
    assert not (a_fns & e_fns), f"function_name overlap: {sorted(a_fns & e_fns)}"
    assert not (a_ast & e_ast), f"normalized AST overlap: {sorted(a_ast & e_ast)}"


def main() -> None:
    skip_arena = "--skip-arena" in sys.argv
    ref = DeterministicReferee(min_broken_tests=1, max_broken_tests=2, timeout_seconds=1.5)

    if skip_arena and OUT_ARENA.exists():
        arena = [CodeProblem.model_validate(item) for item in json.loads(OUT_ARENA.read_text(encoding="utf-8"))]
        print(f"Loaded existing {OUT_ARENA} ({len(arena)} problems)", flush=True)
    else:
        print("Building HumanEvalPack arena pool...", flush=True)
        arena, a_stats = _build_humanevalpack_pool(ref)
        print(f"HumanEvalPack arena pool: {len(arena)} valid 5-test problems | stats={dict(a_stats)}", flush=True)
        assert len(arena) >= 100, f"Need at least 100 valid HumanEvalPack problems, got {len(arena)}"
        OUT_ARENA.write_text(
            json.dumps([p.model_dump() for p in arena], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {OUT_ARENA} ({len(arena)} problems)", flush=True)

    print("Building Exam Pool 65 (MLCQ 8 + QuixBugs 40 + Agent-Green 12 + CleanVul 5)...", flush=True)
    exam, e_stats = _build_exam_pool_65(ref)
    print(f"Exam pool: {len(exam)} valid 5-test problems | stats={dict(e_stats)}", flush=True)

    _assert_disjoint(arena, exam)
    print("Disjointness check PASSED: 0 problem_id, 0 function_name, 0 normalized-AST overlaps.", flush=True)

    OUT_EXAM.write_text(
        json.dumps([p.model_dump() for p in exam], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT_EXAM} ({len(exam)} problems)", flush=True)


if __name__ == "__main__":
    main()
