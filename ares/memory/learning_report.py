"""Memory learning report: a human-readable JSON snapshot of what each agent has learned.

Produced at the end of every self-play run (`outputs/memory_learning_report.json`) and on demand
from an existing memory store via `--memory-report <store_dir|bundle>`.

It answers:
  * What did the Attacker learn?  (winning / caught diffs, mistakes, best strategies)
  * What did the Defender learn?  (verified repair diffs, failed repairs, per-defect knowledge)
  * What is EXCLUDED from the Defender?  (rejected / invalid-attack / legacy clean lessons)
  * What would each agent actually see right now?  (retrieval preview per exam problem)
  * Is memory healthy?  (prompt size vs. context window, lesson mix, store size)
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ares.memory.cognee_memory import CogneeMemoryManager
from ares.models import CodeProblem

REPORT_SCHEMA = "ares-memory-learning-report-1.0"
# Rough chars-per-token for mixed English + Python. Code tokenizes denser than prose, so this is
# deliberately conservative (over-estimates tokens). Real counts come from Ollama `prompt_eval_count`.
CHARS_PER_TOKEN_ESTIMATE = 3.2

_ATTACKER_OUTCOME_BY_VALIDITY = {
    "invalid_no_op_attack": "no_op (all tests passed)",
    "invalid_over_broken_attack": "over_broken (>2 tests broken)",
    "invalid_syntax_or_timeout": "syntax_or_timeout",
}


def _attacker_outcome(ep: dict[str, Any]) -> str:
    validity = ep.get("attack_validity") or "unknown"
    if validity == "valid_subtle_attack":
        return "win (evaded Defender)" if ep.get("winner") == "attacker" else "caught by Defender"
    return _ATTACKER_OUTCOME_BY_VALIDITY.get(validity, "unknown")


def _defender_exclusion_reason(ep: dict[str, Any]) -> str | None:
    """Why an episode is NOT used as a Defender lesson (None = it is used)."""
    if ep.get("defender_skipped"):
        return "defender_skipped (rejected by referee gate)"
    validity = ep.get("attack_validity") or "unknown"
    if validity == "unknown":
        return "unknown_attack_validity (legacy schema)"
    if validity != "valid_subtle_attack":
        return f"invalid_attack ({validity})"
    if not ep.get("defender_lesson"):
        return "empty_lesson"
    return None


def _episode_ref(ep: dict[str, Any]) -> dict[str, Any]:
    return {
        "turn_id": ep.get("turn_id"),
        "problem_id": ep.get("problem_id"),
        "function_name": ep.get("function_name"),
    }


def _file_size_kb(path: Path) -> float | None:
    try:
        return round(path.stat().st_size / 1024.0, 1)
    except OSError:
        return None


def _default_mutated_code(problem: CodeProblem) -> str:
    if problem.candidate_mutations:
        return problem.candidate_mutations[0].mutated_code
    return problem.clean_code


def build_memory_learning_report(
    memory: CogneeMemoryManager,
    preview_problems: list[CodeProblem] | None = None,
    attacker: Any | None = None,
    defender: Any | None = None,
    num_ctx: int | None = None,
    max_listed: int = 50,
    raw_defender_in_context: list[str] | None = None,
) -> dict[str, Any]:
    """Build the learning report dict.

    Never changes stored memory (episodes, knowledge, files). The retrieval preview calls the
    normal retrieve_* functions, so with the Cognee backend it does run Cognee searches.
    """
    episodes = list(memory.episodes)
    n_eps = len(episodes)

    # ---------------- Attacker ----------------
    att_outcomes = Counter(_attacker_outcome(ep) for ep in episodes)
    winning = [ep for ep in episodes if _attacker_outcome(ep).startswith("win")]
    caught = [ep for ep in episodes if _attacker_outcome(ep) == "caught by Defender"]
    strategies = []
    for key, st in memory.attacker_strategy_stats.items():
        uses = int(st.get("uses", 0))
        strategies.append(
            {
                "problem_id": st.get("problem_id"),
                "strategy": st.get("strategy_name") or key,
                "defect_type": st.get("defect_type"),
                "uses": uses,
                "valid_attacks": int(st.get("valid_attacks", 0)),
                "attacker_wins": int(st.get("attacker_wins", 0)),
                "caught_by_defender": int(st.get("caught_by_defender", 0)),
                "over_broken": int(st.get("over_broken", 0)),
                "last_attack_diff": st.get("last_attack_diff", ""),
            }
        )
    strategies.sort(key=lambda s: (s["attacker_wins"], s["valid_attacks"], -s["uses"]), reverse=True)

    attacker_section = {
        "episodes_by_outcome": dict(att_outcomes),
        "valid_attack_share_pct": (
            round(100.0 * (len(winning) + len(caught)) / n_eps, 2) if n_eps else None
        ),
        "winning_attacks": [
            {
                **_episode_ref(ep),
                "defect_type": ep.get("injected_defect_type"),
                "strategy": ep.get("attack_strategy"),
                "attack_diff": ep.get("attack_diff", ""),
            }
            for ep in winning[-max_listed:]
        ],
        "caught_attacks": [
            {
                **_episode_ref(ep),
                "defect_type": ep.get("injected_defect_type"),
                "strategy": ep.get("attack_strategy"),
                "attack_diff": ep.get("attack_diff", ""),
            }
            for ep in caught[-max_listed:]
        ],
        "top_strategies": strategies[:15],
        "recent_in_context_lessons": list(memory.attacker_in_context),
    }

    # ---------------- Defender ----------------
    used = [ep for ep in episodes if _defender_exclusion_reason(ep) is None]
    excluded = Counter(
        reason for ep in episodes if (reason := _defender_exclusion_reason(ep)) is not None
    )
    verified = [ep for ep in used if ep.get("defense_repaired_all_tests")]
    failed = [ep for ep in used if not ep.get("defense_repaired_all_tests")]

    knowledge = {}
    for defect, dk in sorted(memory.defender_repair_knowledge.items()):
        enc = int(dk.get("encounters", 0))
        rep = int(dk.get("repairs_succeeded", 0))
        knowledge[defect] = {
            "encounters": enc,
            "repairs_succeeded": rep,
            "repair_success_rate_pct": round(100.0 * rep / enc, 2) if enc else None,
            "classifications_succeeded": int(dk.get("classifications_succeeded", 0)),
            "verified_repair_diffs": list(dk.get("verified_repair_diffs", [])),
            "functions_with_verified_repair": sorted(dk.get("verified_repairs", {}).keys()),
        }

    filtered_ic = memory._filter_defender_in_context(memory.defender_in_context)
    # Bundle import already drops legacy lessons; pass the raw list to count what was dropped
    raw_ic = (
        raw_defender_in_context
        if raw_defender_in_context is not None
        else memory.defender_in_context
    )
    defender_section = {
        "usable_lesson_episodes": len(used),
        "verified_repair_lessons": len(verified),
        "failed_repair_lessons": len(failed),
        "excluded_episodes": dict(excluded),
        "excluded_legacy_in_context_lessons": len(
            [ic for ic in raw_ic if ic and ic not in filtered_ic]
        ),
        "knowledge_by_defect": knowledge,
        "verified_repairs": [
            {
                **_episode_ref(ep),
                "ground_truth_defect": ep.get("ground_truth_defect"),
                "predicted_defect": ep.get("predicted_defect_type"),
                "classification_correct": ep.get("classification_correct"),
                "repair_diff": ep.get("repair_diff", ""),
            }
            for ep in verified[-max_listed:]
        ],
        "failed_repairs": [
            {
                **_episode_ref(ep),
                "ground_truth_defect": ep.get("ground_truth_defect"),
                "predicted_defect": ep.get("predicted_defect_type"),
                "lesson": ep.get("defender_lesson", ""),
            }
            for ep in failed[-max_listed:]
        ],
        "recent_in_context_lessons": filtered_ic,
    }

    # ---------------- Retrieval preview (what agents would see now) ----------------
    preview: list[dict[str, Any]] = []
    prompt_chars: list[int] = []
    for problem in preview_problems or []:
        row: dict[str, Any] = {"problem_id": problem.problem_id, "function_name": problem.function_name}
        att_mems = memory.retrieve_attacker_memories(problem)
        row["attacker_memories"] = att_mems
        if hasattr(attacker, "build_prompts"):
            sp, up = attacker.build_prompts(problem, att_mems)
            row["attacker_prompt_chars"] = len(sp) + len(up)
            prompt_chars.append(row["attacker_prompt_chars"])
        mutated = _default_mutated_code(problem)
        def_mems = memory.retrieve_defender_memories(problem, mutated, [])
        row["defender_memories"] = def_mems
        if hasattr(defender, "build_prompts"):
            sp, up = defender.build_prompts(problem, mutated, None, def_mems)
            row["defender_prompt_chars"] = len(sp) + len(up)
            prompt_chars.append(row["defender_prompt_chars"])
        preview.append(row)

    # ---------------- Health ----------------
    warnings: list[str] = []
    max_chars = max(prompt_chars) if prompt_chars else None
    est_tokens = round(max_chars / CHARS_PER_TOKEN_ESTIMATE) if max_chars else None
    # Output budget mirrors LocalLLMClient.generate_json (max 1792 tokens)
    output_budget = 1792
    if num_ctx and est_tokens is not None and est_tokens + output_budget > num_ctx:
        warnings.append(
            f"Largest prompt is ~{est_tokens} tokens (estimate); with up to {output_budget} output "
            f"tokens it may exceed num_ctx={num_ctx}. Ollama silently truncates the START of the "
            f"prompt (system rules). Measure `prompt_eval_count` or raise num_ctx."
        )
    if n_eps and attacker_section["valid_attack_share_pct"] is not None and attacker_section["valid_attack_share_pct"] < 30:
        warnings.append(
            f"Only {attacker_section['valid_attack_share_pct']}% of episodes are valid attacks; "
            f"the Defender has few real lessons to learn from."
        )
    if len(used) < 5:
        warnings.append(f"Defender has only {len(used)} usable lesson episode(s).")
    if defender_section["excluded_legacy_in_context_lessons"]:
        warnings.append(
            f"{defender_section['excluded_legacy_in_context_lessons']} legacy in-context Defender "
            f"lesson(s) are filtered out (pre referee-gate clean/no-op lessons)."
        )

    health = {
        "max_prompt_chars": max_chars,
        "max_prompt_tokens_estimate": est_tokens,
        "chars_per_token_estimate": CHARS_PER_TOKEN_ESTIMATE,
        "num_ctx": num_ctx,
        "store_files_kb": {
            "sqlite": _file_size_kb(Path(memory.sqlite_path)),
            "bundle_json": _file_size_kb(Path(memory.bundle_path)),
        },
        "warnings": warnings,
    }

    return {
        "schema": REPORT_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "memory_backend": memory.active_backend,
        "store_dir": str(memory.store_dir),
        "totals": {
            "episodes": n_eps,
            "knowledge_graph_nodes": len(memory.nodes),
            "knowledge_graph_edges": len(memory.edges),
            "tracked_attack_strategies": len(memory.attacker_strategy_stats),
            "defender_defect_categories": len(memory.defender_repair_knowledge),
        },
        "health": health,
        "attacker": attacker_section,
        "defender": defender_section,
        "retrieval_preview": preview,
    }
