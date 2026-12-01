"""Bounded Defender-owned repair proposals with referee feedback, never oracle patches."""
from __future__ import annotations

import ast
import copy
import json
import time

from ares.models import DefenderOutput, canonical_prediction, safe_bool, safe_int, VALID_DEFECT_CATEGORIES
from ares.agents.repair_debugging import stagnation_reason, same_observations, normalize_analysis, compact_trace, fit_prompt
from ares.agents.source_patch import apply_source_patch, numbered_source, readable_trace, relevance_reason

REPAIR_PROTOCOL = "source-anchored-repair-v1"


def feedback(suite, originally_passing, blind=False):
    preserved = suite.syntax_valid and not suite.timed_out and set(originally_passing).issubset(suite.passed_test_ids)
    result = {"passed": suite.passed_count, "total": suite.total_tests,
              "syntax_valid": suite.syntax_valid, "timed_out": suite.timed_out,
              "preserved_originally_passing_tests": preserved}
    if not blind:
        result["failures"] = [{"test_id": t.test_id, "call": t.call_expr,
            "expected": t.expected_output, "actual": t.actual_output, "error": t.error_message}
            for t in suite.test_details if not t.passed]
        result["validation_error"] = suite.syntax_or_runtime_error
    return result


def generate(agent, problem, mutated_code, attacker_suite, referee, memories, budget=3, on_proposal=None):
    if not 1 <= budget <= 3 or len(problem.test_cases) != 5:
        raise ValueError("Repair protocol requires 1-3 proposals and five training tests")
    if not attacker_suite.syntax_valid or attacker_suite.timed_out or attacker_suite.failed_count not in (1, 2):
        raise ValueError("Repair protocol requires a referee-accepted attack")
    if not agent.llm_client.is_live_llm_available():
        raise RuntimeError("Live configured LLM required; no repair heuristic fallback")
    # Use only the review artifact, specification, permitted training tests, own memory.
    # In particular, never pass the original CodeProblem.clean_code/candidate catalog here.
    view = problem.model_copy(update={"clean_code": mutated_code, "candidate_mutations": []})
    requested_mode = getattr(agent, "repair_patch_mode", "auto")
    structured_mode = requested_mode == "structured"
    system = (
        "Repair validated failing code; preserve passing cases. Trace values/branches to find the faulty path. "
        "Return JSON: is_defective, predicted_defect_type, defect_location_line(integer), "
        "failure_analysis(text or {input,expected,actual,error/explanation}), "
        "root_cause_hypothesis(suspected line/branch and HOW it causes the mismatch), "
        "diagnosis, defense_strategy(minimal edit consistent with hypothesis), repaired_code(full source). "
        "Reject unchanged/redundant edits. After failure revise hypothesis using behavioral evidence. "
        "Success needs referee tests. Categories: " + ", ".join(sorted(VALID_DEFECT_CATEGORIES)) + "."
    )
    if structured_mode:
        system = (
            "Repair the faulty path; preserve passing cases. JSON: is_defective, predicted_defect_type, "
            "failure_analysis(text or input/expected/actual/error object), root_cause_hypothesis(HOW the source causes failure), "
            "evidence(observed line/values), diagnosis, defense_strategy, "
            "patch:{start_line:int,end_line:int,original:string,replacement:string}. "
            "One inclusive span; exact original includes indentation, no final newline or number prefix. "
            "Minimal edit to ORIGINAL SOURCE only, never trace observations. "
            "After failure update hypothesis/edit. No no-ops or repaired_code. Categories: "
            + ", ".join(sorted(VALID_DEFECT_CATEGORIES)) + ".")
    user_base = (f"Problem: {view.problem_id}; function: {view.function_name}\n"
        f"Specification: {view.description}\n" +
        (f"BEGIN EDITABLE SOURCE (stable original line numbers)\n{numbered_source(mutated_code)}\nEND EDITABLE SOURCE\n"
         if structured_mode else f"Review artifact:\n{mutated_code}\n") +
        "ACCEPTED-ATTACK CONTRACT: the review artifact is known to fail. Repair it.\n")
    if agent.blind_mode:
        user_base += "Five training tests are hidden; feedback will contain aggregate results only."
    else:
        user_base += "Training test definitions:\n" + "\n".join(
            f"{t.test_id}: {t.call_expr} == {t.expected_output!r}" for t in view.test_cases)
    initial_feedback = feedback(attacker_suite, attacker_suite.passed_test_ids, agent.blind_mode)
    prompt_initial = initial_feedback
    if structured_mode and not agent.blind_mode:
        # Calls are already written out under the visible test IDs above.
        prompt_initial = {**initial_feedback, "failures": [{k:v for k,v in f.items() if k != "call"}
            for f in initial_feedback.get("failures",[])]}
    user_base += "\nOBSERVED INITIAL FAILURE:\n" + json.dumps(prompt_initial, default=repr, separators=(",", ":"))
    trace_evidence = None
    if not agent.blind_mode:
        failed_test = next((t for t in view.test_cases if t.test_id in attacker_suite.failed_test_ids), None)
        if failed_test is not None:
            trace_evidence = referee.trace_failing_test(mutated_code, failed_test)
            user_base += ("\nBOUNDED BUGGY-PROGRAM TRACE (diagnostic, not a correctness oracle):\n"
                          + (readable_trace(trace_evidence) if structured_mode else compact_trace(trace_evidence)))
    proposals = []
    last = DefenderOutput(is_defective=False, predicted_defect_type="clean", repaired_code=mutated_code,
        diagnosis="No usable repair response", defense_strategy="repair generation failed", used_llm=True)
    last_suite = attacker_suite
    for number in range(1, budget+1):
        started = time.perf_counter()
        proposal = {"proposal_number": number, "status": "started", "docker_evaluated": False,
                    "referee_evaluated": False,
                    "patch_mode": "structured" if structured_mode else "legacy_full_function",
                    "structured_patch_valid": False, "patch_applied": False, "verified_successful_repair": False,
                    "feedback_received": proposals[-1]["feedback"] if proposals else initial_feedback,
                    "trace_evidence": trace_evidence if number == 1 else None}
        if on_proposal:
            on_proposal(dict(proposal))
        user = user_base
        if proposals:
            previous = proposals[-1]
            if structured_mode and not previous.get("patch_applied") and not previous.get("referee_evaluated"):
                # Nothing changed the review artifact. Exact anchor/schema feedback
                # below explains the rejection; repeating the rejected replacement
                # and untested hypothesis adds no executed behavioral evidence.
                edit = previous.get("structured_patch")
                user += f"\nPREVIOUS PROPOSAL {previous['proposal_number']}: no applied patch."
                if isinstance(edit, dict):
                    user += f" Selected span {edit.get('start_line')}..{edit.get('end_line')}."
                user += "\n"
            else:
                # Applied/evaluated patches still need their code and hypothesis
                # to interpret new test failures. Legacy prompts are unchanged.
                previous_code = (json.dumps(previous["structured_patch"], separators=(",", ":"))
                    if previous.get("patch_mode") == "structured" else previous.get("repaired_code", "[no usable patch]"))
                if previous_code.strip() == mutated_code.strip():
                    previous_code = "[identical to the review artifact above]"
                user += "\nYOUR PREVIOUS PATCH:\n" + previous_code
                user += "\nPREVIOUS HYPOTHESIS:\n" + str(previous.get("root_cause_hypothesis", "missing"))
            # These verbose fields are already explicit in the system contract and
            # raw/normalized audit. Do not duplicate them into the context window.
            prompt_feedback = {k:v for k,v in proposals[-1]["feedback"].items()
                               if k not in ("normalized_failure_analysis", "instruction") and
                               (k not in initial_feedback or v != initial_feedback[k])}
            if structured_mode:
                # Unchanged initial observations remain above. Keep new failure
                # evidence; avoid repeating static audit metadata into the prompt.
                prompt_feedback = {k:v for k,v in prompt_feedback.items()
                                   if k not in ("hypothesis_status", "source_line_count", "executed")}
            else:
                prompt_feedback["other_observations"] = "unchanged from initial feedback above"
            user += "\nREFEREE FEEDBACK:\n" + json.dumps(prompt_feedback, default=repr, separators=(",", ":"))
        try:
            user, prompt_budget = fit_prompt(system, user, memories, agent.llm_client.num_ctx,
                                             output_tokens=512 if structured_mode else 768)
        except ValueError:
            proposal.update(status="infrastructure_error", reason="repair_prompt_exceeds_context",
                runtime_seconds=time.perf_counter()-started)
            if on_proposal:
                on_proposal(proposal)
            raise
        proposal["prompt_budget"] = prompt_budget
        payload = agent.llm_client.generate_json(system, user, max_output_tokens=prompt_budget["reserved_output_tokens"])
        proposal["raw_response"] = copy.deepcopy(payload)
        valid = isinstance(payload, dict) and isinstance(payload.get("repaired_code"), str) and bool(payload["repaired_code"].strip())
        reason = "missing_or_invalid_repair_response"
        if isinstance(payload, dict) and (structured_mode or "patch" in payload):
            proposal["patch_mode"] = "structured"
            proposal["structured_patch"] = copy.deepcopy(payload.get("patch"))
            applied = apply_source_patch(mutated_code, payload.get("patch"))
            proposal.update({k: applied[k] for k in ("structured_patch_valid", "patch_applied")})
            reason = applied["reason"] or "invalid_syntax_or_missing_function"
            valid = applied["patch_applied"]
            # The only synthesized code is the exact application of the model's edit.
            # No oracle, alternative candidate, or automatic correction is involved.
            payload = {**payload, "repaired_code": applied["code"],
                "defect_location_line": payload.get("defect_location_line", payload.get("patch", {}).get("start_line") if isinstance(payload.get("patch"),dict) else None)}
            predicted = canonical_prediction(payload.get("predicted_defect_type"))
            last = DefenderOutput(is_defective=safe_bool(payload.get("is_defective"),default=predicted!="clean"),
                predicted_defect_type=predicted,raw_predicted_defect_type=payload.get("predicted_defect_type"),
                defect_location_line=safe_int(payload.get("defect_location_line"),1),
                diagnosis=str(payload.get("diagnosis") or ""),defense_strategy=str(payload.get("defense_strategy") or ""),
                repaired_code=applied["code"] or mutated_code,used_llm=True)
            last_suite = None
            if applied["code"] is None:
                proposal.update({k:payload.get(k) for k in ("failure_analysis", "root_cause_hypothesis", "evidence", "diagnosis", "is_defective", "predicted_defect_type")})
                proposal["failure_analysis"] = normalize_analysis(payload.get("failure_analysis"))
                if "patch" not in proposal["raw_response"]:
                    reason = "missing_structured_patch"
        elif valid:
            proposal["patch_mode"] = "legacy_full_function"
        if valid:
            code = payload["repaired_code"]
            proposal.update({key: payload.get(key) for key in (
                "is_defective", "predicted_defect_type", "defect_location_line", "diagnosis", "defense_strategy", "repaired_code",
                "failure_analysis", "root_cause_hypothesis")})
            proposal["evidence"] = payload.get("evidence")
            proposal["failure_analysis"] = normalize_analysis(payload.get("failure_analysis"))
            try:
                tree = ast.parse(code)
                original = ast.parse(mutated_code)
                signature = lambda t: next(ast.dump(n.args) for n in ast.walk(t)
                    if isinstance(n, ast.FunctionDef) and n.name == problem.function_name)
                valid = signature(tree) == signature(original)
                reason = "changed_function_interface"
                if valid and proposal["patch_mode"] == "structured":
                    irrelevant = relevance_reason(mutated_code, code, problem.function_name)
                    if irrelevant:
                        valid, reason = False, irrelevant
            except (SyntaxError, StopIteration):
                valid, reason = False, "invalid_syntax_or_missing_function"
        if valid:
            predicted = canonical_prediction(payload.get("predicted_defect_type"))
            # Preserve the model's claim even if contradicted by tests; do not synthesize a fix/diagnosis.
            last = DefenderOutput(is_defective=safe_bool(payload.get("is_defective"), default=predicted!="clean"),
                predicted_defect_type=predicted, defect_location_line=safe_int(payload.get("defect_location_line"), 1),
                raw_predicted_defect_type=payload.get("predicted_defect_type"),
                diagnosis=str(payload.get("diagnosis") or ""), defense_strategy=str(payload.get("defense_strategy") or ""),
                repaired_code=code, used_llm=True)
            analysis_errors = []
            if proposal["failure_analysis"] is None:
                analysis_errors.append("invalid_failure_analysis")
            if not isinstance(payload.get("root_cause_hypothesis"), str) or not payload["root_cause_hypothesis"].strip():
                analysis_errors.append("missing_root_cause_hypothesis")
            if proposal["patch_mode"] == "structured" and (not isinstance(payload.get("evidence"),str) or not payload["evidence"].strip()):
                analysis_errors.append("missing_patch_evidence")
            line = payload.get("defect_location_line")
            if type(line) is not int or not 1 <= line <= len(mutated_code.splitlines()):
                analysis_errors.append("invalid_fault_location")
            stagnation = stagnation_reason(code, [mutated_code] + [p["repaired_code"] for p in proposals if p.get("repaired_code")])
            hypothesis_key = " ".join(str(payload.get("root_cause_hypothesis", "")).casefold().split())
            repeated_hypothesis = any(hypothesis_key == " ".join(str(p.get("root_cause_hypothesis", "")).casefold().split())
                for p in proposals if p.get("status") == "rejected" and
                (p.get("feedback", {}).get("unchanged_visible_test_observations") or
                 p.get("feedback", {}).get("hypothesis_status") == "requires_different_hypothesis"))
            if repeated_hypothesis and not stagnation:
                stagnation = "repeated_failed_hypothesis"
            if analysis_errors or stagnation:
                reason = stagnation or analysis_errors[0]
                result = feedback(attacker_suite, attacker_suite.passed_test_ids, agent.blind_mode)
                result.update(validation_error=reason, executed=False,
                    response_format_errors=analysis_errors, normalized_failure_analysis=proposal["failure_analysis"],
                    hypothesis_status="requires_different_hypothesis", hypothesis_contradicted=None,
                    instruction=("Provide substantive analysis and a hypothesis using the specification; explain the faulty source line and make a different minimal edit."
                        if agent.blind_mode else "Use nonempty analysis text or an input/expected/actual/error object and a hypothesis. Identify the faulty source line from the trace; explain its effect and make a different minimal edit."))
                # last_suite must correspond to the returned artifact, even after a
                # previous substantive patch. Never score stale cached observations.
                last_suite = None
                proposal.update(status="rejected", reason=reason, feedback=result)
                proposal["runtime_seconds"] = time.perf_counter()-started
                proposals.append(proposal)
                if on_proposal:
                    on_proposal(proposal)
                continue
            try:
                last_suite = referee.execute_test_suite(code, problem.test_cases)
            except Exception:
                proposal.update(status="infrastructure_error", reason="docker_evaluation_failed",
                    runtime_seconds=time.perf_counter()-started)
                if on_proposal:
                    on_proposal(proposal)
                raise
            result = feedback(last_suite, attacker_suite.passed_test_ids, agent.blind_mode)
            success = last_suite.syntax_valid and not last_suite.timed_out and last_suite.passed_count == 5 and result["preserved_originally_passing_tests"]
            result.update(hypothesis_status="predicted_fix_supported" if success else "predicted_fix_contradicted",
                normalized_failure_analysis=proposal["failure_analysis"],
                hypothesis_contradicted=not success, root_cause_verified=False,
                unchanged_visible_test_observations=same_observations(last_suite, attacker_suite),
                instruction="Verified on training tests." if success else "The claimed fix did not resolve the observed failure. Revise the hypothesis; do not repeat equivalent edits.")
            proposal.update(status="accepted" if success else "rejected", referee_evaluated=True,
                docker_evaluated=bool(last_suite.syntax_valid and last_suite.test_details),
                verified_successful_repair=bool(success),
                feedback=result, suite=last_suite.model_dump(), reason="verified_repair" if success else
                ("ineffective_patch" if result["unchanged_visible_test_observations"] else "repair_tests_failed"))
        else:
            result = {"validation_error": reason, "executed": False,
                "hypothesis_status": "requires_different_hypothesis",
                "instruction": "Use the actual editable source span and an updated hypothesis; trace observations are read-only."}
            if proposal["patch_mode"] == "structured":
                result["source_line_count"] = len(mutated_code.splitlines())
                if reason == "original_text_mismatch":
                    result["anchor_mismatch"] = {
                        "expected_original": applied["expected_original"],
                        "final_newline": applied["source_span_final_newline"],
                        "message": "Copy expected_original exactly into original; keep the selected span. Exclude final_newline."
                    }
                    # Anchor formatting has not tested or contradicted the model's
                    # hypothesis. Request its correction, not a different line/fix.
                    result["hypothesis_status"] = "not_evaluated_anchor_mismatch"
                    result["instruction"] = "Correct the source anchor using anchor_mismatch.expected_original; retain the selected line/span."
            proposal.update(status="rejected", reason=reason, feedback=result)
        proposal["runtime_seconds"] = time.perf_counter()-started
        proposals.append(proposal)
        if on_proposal:
            on_proposal(proposal)
        if proposal["status"] == "accepted":
            break
    last.repair_attempts = proposals
    last.repair_protocol = {"schema": REPAIR_PROTOCOL, "budget": budget,
        "requested_patch_mode": requested_mode,
        "last_model_proposal_number": proposals[-1]["proposal_number"],
        "classification_protocol": "canonical-or-unknown-v1",
        "model": agent.llm_client.model_name, "model_digest": getattr(agent.llm_client,"model_digest",None),
        "first_attempt_success": proposals[0]["status"] == "accepted", "final_success": proposals[-1]["status"] == "accepted",
        "initial_diagnosis": {"is_defective":None if proposals[0].get("is_defective") is None else safe_bool(proposals[0]["is_defective"]),
            "raw_is_defective":proposals[0].get("is_defective"),
            "predicted_defect_type":proposals[0].get("predicted_defect_type"),"diagnosis":proposals[0].get("diagnosis")}}
    # Static rejections have no verified suite for the proposed artifact. Retain the
    # last independently tested artifact for scoring, while auditing all proposals.
    if last_suite is None:
        evaluated = next((p for p in reversed(proposals) if p.get("referee_evaluated")), None)
        if evaluated:
            last.repaired_code = evaluated["repaired_code"]
            from ares.models import SuiteExecutionResult
            last_suite = SuiteExecutionResult.model_validate(evaluated["suite"])
        else:
            last.repaired_code = mutated_code
            last_suite = attacker_suite
        last.repair_protocol["scored_artifact"] = "last_referee_evaluated_or_original_attack"
        last.repair_protocol["scored_proposal_number"] = evaluated["proposal_number"] if evaluated else None
    else:
        evaluated = next((p for p in reversed(proposals) if p.get("referee_evaluated")), None)
        last.repair_protocol["scored_proposal_number"] = evaluated["proposal_number"] if evaluated else None
        last.repair_protocol["scored_artifact"] = "last_referee_evaluated_or_original_attack"
    return last, last_suite
