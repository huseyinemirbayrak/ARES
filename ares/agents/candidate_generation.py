"""Bounded live-LLM selection of newly derived AST edits; no stored bug templates."""
from __future__ import annotations

import ast
import copy
import difflib
import time

from ares.agents.ast_mutator import ASTSurgicalMutator
from ares.models import AttackerOutput, CandidateMutation, SuiteExecutionResult
from ares.referee.deterministic_referee import _check_code_safety


def integrity(problem, code):
    """Require a genuine single-site edit, unchanged interface and statement skeleton."""
    try:
        before, after = ast.parse(problem.clean_code), ast.parse(code)
    except SyntaxError:
        return False, "invalid_python_syntax"
    unsafe = _check_code_safety(after)
    if unsafe:
        return False, "unsafe_code"
    signature = lambda tree: [(n.name, ast.dump(n.args), ast.dump(n.returns) if n.returns else None)
                              for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if signature(before) != signature(after):
        return False, "changed_function_interface"
    imports = lambda tree: [ast.dump(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    if imports(before) != imports(after):
        return False, "changed_imports"
    skeleton = lambda tree: [type(n).__name__ for n in ast.walk(tree) if isinstance(n, ast.stmt)]
    if skeleton(before) != skeleton(after):
        return False, "changed_statement_structure"
    strings = lambda tree: [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    if strings(before) != strings(after):
        return False, "changed_string_literals"
    a, b = ast.unparse(before).splitlines(), ast.unparse(after).splitlines()
    edits = [op for op in difflib.SequenceMatcher(a=a, b=b).get_opcodes() if op[0] != "equal"]
    if not edits:
        return False, "ast_identical"
    if len(edits) != 1 or edits[0][0] != "replace" or max(edits[0][2]-edits[0][1], edits[0][4]-edits[0][3]) > 2:
        return False, "not_a_localized_1_or_2_line_edit"
    return True, "localized_edit"


def derive_candidates(problem, quality_audit=None):
    candidates = ASTSurgicalMutator.generate_candidates(problem.clean_code, problem.function_name)
    tree = ast.parse(problem.clean_code)
    function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == problem.function_name)
    # Additional deterministic numeric boundary sites, derived from this function only.
    # No test answers, pre-authored mutations, or ground-truth fixes are consulted.
    nodes = list(ast.walk(function))
    for index, node in enumerate(nodes):
        if isinstance(node, ast.Constant) and type(node.value) is int and -2 <= node.value <= 10:
            for delta in (-1, 1):
                clone = copy.deepcopy(tree)
                target = next(n for n in ast.walk(clone) if isinstance(n, ast.FunctionDef) and n.name == problem.function_name)
                list(ast.walk(target))[index].value += delta
                code = ast.unparse(clone) + "\n"
                candidates.append(CandidateMutation(mutation_id=f"NUM_{index}_{delta}",
                    defect_type="off_by_one_boundary", strategy_name=f"Numeric boundary {node.value} -> {node.value+delta}",
                    targeted_edge_case="Numeric boundary", mutated_code=code, explanation="Single numeric AST site edit"))
    unique = {}
    for candidate in candidates:
        if integrity(problem, candidate.mutated_code)[0]:
            unique.setdefault(ast.dump(ast.parse(candidate.mutated_code)), candidate)
    from ares.agents.candidate_quality import assess
    ranked=[]
    for candidate in unique.values():
        allowed,reason,rank=assess(problem.clean_code,candidate.mutated_code)
        if quality_audit is not None:
            quality_audit.append({"candidate_id":candidate.mutation_id,"strategy":candidate.strategy_name,
                "mutated_code":candidate.mutated_code,"eligible":allowed,"quality_reason":reason,"rank":rank})
        if allowed:
            ranked.append((rank,candidate))
    return [c for _,c in sorted(ranked,key=lambda x:x[0])]


def generate(agent, problem, memory, referee, memories, budget=3, on_candidate=None):
    if len(problem.test_cases) != 5:
        raise ValueError("Candidate protocol requires exactly five deterministic tests")
    if not 1 <= budget <= 3:
        raise ValueError("Candidate budget must be between 1 and 3")
    if not agent.llm_client.is_live_llm_available():
        raise RuntimeError("Live configured LLM required; no candidate heuristic/mock fallback")
    quality_audit=[]
    pool = derive_candidates(problem,quality_audit)
    attempts, seen = [], set()
    last_output = AttackerOutput(mutated_code=problem.clean_code, injected_defect_type="off_by_one_boundary",
        targeted_edge_case="none", attack_strategy="candidate budget exhausted", explanation="No candidate accepted", used_llm=True)
    last_suite = SuiteExecutionResult(syntax_valid=False, total_tests=5, passed_count=0, failed_count=0,
                                     syntax_or_runtime_error="No accepted integrity-valid candidate")
    system = (
        "You are the ARES adversarial mutation selector. Select one localized AST edit derived from the current function. "
        "Aim for exactly 1 or 2 failures among five tests. Preserve nominal behavior. "
        "Return ONLY JSON {\"candidate_id\": \"ID\"}. Do not rewrite code. "
        "Use referee feedback to avoid ineffective (0 failures) or destructive (3-5 failures) edits. "
        "Retrieved lessons are private Attacker experience, not guaranteed answers."
    )
    _, task = agent.build_prompts(problem, [])
    for number in range(1, budget+1):
        remaining = [c for c in pool if c.mutation_id not in seen][:12]
        if not remaining:
            break
        started = time.perf_counter()
        attempt = {"candidate_number": number, "status": "started", "docker_evaluated": False,
                   "model": agent.llm_client.model_name}
        if on_candidate:
            on_candidate(dict(attempt))
        catalog = []
        for c in remaining:
            diff = "\n".join(difflib.unified_diff(ast.unparse(ast.parse(problem.clean_code)).splitlines(),
                ast.unparse(ast.parse(c.mutated_code)).splitlines(), n=0))
            catalog.append({"candidate_id": c.mutation_id, "strategy": c.strategy_name, "diff": diff})
        import json
        user = task + "\nAST edit catalog:\n" + json.dumps(catalog) + "\nPrivate lessons:\n" + "\n".join(memories)
        user += "\nPrior candidate feedback:\n" + json.dumps([{k:a.get(k) for k in
            ("candidate_id", "strategy", "reason", "observed_failures")} for a in attempts])
        payload = agent.llm_client.generate_json(system, user)
        selected = next((c for c in remaining if payload and payload.get("candidate_id") == c.mutation_id), None)
        if selected is None:
            attempt.update(status="rejected", reason="missing_or_invalid_candidate_id", llm_no_output=not bool(payload))
        else:
            seen.add(selected.mutation_id)
            attempt.update(candidate_id=selected.mutation_id, strategy=selected.strategy_name, mutated_code=selected.mutated_code)
            valid, reason = integrity(problem, selected.mutated_code)
            if valid:
                try:
                    accepted, validation_reason, suite = referee.validate_attack_candidate(problem, selected.mutated_code)
                except Exception:
                    attempt.update(status="infrastructure_error", reason="docker_evaluation_failed",
                                   runtime_seconds=time.perf_counter()-started)
                    if on_candidate:
                        on_candidate(attempt)
                    raise
                attempt.update(docker_evaluated=True, observed_failures=suite.failed_count, suite=suite.model_dump())
                reason = ("accepted_1_or_2_of_5" if accepted else "syntax_security_or_timeout" if not suite.syntax_valid or suite.timed_out
                          else "ineffective_0_of_5" if suite.failed_count == 0 else "too_destructive_3_to_5_of_5")
                last_suite = suite
            else:
                accepted = False
            attempt.update(status="accepted" if valid and accepted else "rejected", reason=reason)
            last_output = AttackerOutput(mutated_code=selected.mutated_code, injected_defect_type=selected.defect_type,
                targeted_edge_case=selected.targeted_edge_case, attack_strategy=selected.strategy_name,
                expected_failing_tests=attempt.get("observed_failures", 0), explanation="Derived AST edit selected by live model", used_llm=True)
        attempt["runtime_seconds"] = time.perf_counter()-started
        attempts.append(attempt)
        if on_candidate:
            on_candidate(attempt)
        if attempt["status"] == "accepted":
            break
    last_output.candidate_attempts = attempts
    last_output.used_llm = bool(attempts)
    last_output.candidate_generation = {"schema": "bounded-ast-v2-static-quality", "budget": budget,
        "catalog_audit":quality_audit,
        "strategy": "live_llm_selects_fresh_ast_edit", "model": agent.llm_client.model_name,
        "temperature": agent.llm_client.temperature, "seed": getattr(agent.llm_client, "seed", None),
        "model_digest": getattr(agent.llm_client, "model_digest", None), "num_ctx": agent.llm_client.num_ctx,
        "accepted": bool(attempts and attempts[-1]["status"] == "accepted"), "pool_size": len(pool),
        "exhaustion_reason": None if attempts and attempts[-1]["status"] == "accepted" else "no_derived_sites" if not pool else "candidate_budget_or_pool_exhausted"}
    last_output.llm_no_output = bool(attempts) and all(a.get("llm_no_output", False) for a in attempts)
    return last_output, last_suite
