"""Synthetic-run tests for scripts/analyze_run.py (read-only analysis, no LLM)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from ares.models import CodeProblem, UnitTestCase

_spec = importlib.util.spec_from_file_location(
    "analyze_run", Path(__file__).resolve().parent.parent / "scripts" / "analyze_run.py"
)
analyze_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analyze_run)

CLEAN1 = "def f(x):\n    if x < 0:\n        return 0\n    return x + 1\n"
MUT1 = "def f(x):\n    if x < 0:\n        return 0\n    return x + 2\n"
EQUIV1 = "def f(x):\n    # same behaviour\n    if x < 0:\n        return 0\n    return 1 + x\n"
BAD1 = "def f(x):\n    return 0\n"
CLEAN2 = "def g(x):\n    return x * 2\n"
MUT2 = "def g(x):\n    return x * 3\n"

ATT_TAG = "[CAUGHT SUBTLE ATTACK | AST: straight_line_logic | Type: off_by_one_boundary] leaked attacker text"


def _problem(pid: str, fn: str, clean: str) -> CodeProblem:
    return CodeProblem(
        problem_id=pid, title=pid, mlcq_category="x", function_name=fn, description=f"{fn} problem", clean_code=clean,
        test_cases=[UnitTestCase(test_id="T1", description="d", call_expr=f"{fn}(1)", expected_output=2)],
    )


def _turn(tid, pid, mutated, validity, winner, repaired="", llm_failed=False, repaired_ok=False,
          skipped=False, cls_ok=True):
    suite = {"syntax_valid": True, "total_tests": 5, "passed_count": 5, "failed_count": 0}
    return {
        "turn_id": tid, "problem_id": pid, "problem_title": pid, "mlcq_category": "x",
        "attacker_output": {"mutated_code": mutated, "injected_defect_type": "off_by_one_boundary",
                            "used_llm": True, "llm_no_output": llm_failed},
        "defender_output": {"is_defective": not skipped, "repaired_code": repaired, "skipped": skipped,
                            "used_llm": not skipped},
        "verdict": {"turn_id": tid, "problem_id": pid, "attack_validity": validity, "winner": winner,
                    "attacker_suite_result": suite, "defender_suite_result": suite,
                    "ground_truth_defect": "off_by_one_boundary",
                    "classification_correct": cls_ok, "defense_repaired_all_tests": repaired_ok,
                    "defender_skipped": skipped, "attacker_llm_failed": llm_failed},
        "attacker_elo_after": 1200.0, "defender_elo_after": 1200.0,
        "cognee_memory_ids": [] if llm_failed else [f"ep_turn_{tid:04d}_{pid}"],
    }


def _episode(tid, pid, fn, validity, *, att_lesson, def_lesson="", skipped=False, repaired=False,
             repair_diff=""):
    return {
        "episode_id": f"ep_turn_{tid:04d}_{pid}", "turn_id": tid, "problem_id": pid, "function_name": fn,
        "ast_features": ["straight_line_logic"], "injected_defect_type": "off_by_one_boundary",
        "attack_validity": validity, "attack_diff": "x", "repair_diff": repair_diff,
        "winner": "defender", "attacker_lesson": att_lesson, "defender_lesson": def_lesson,
        "defender_skipped": skipped, "defense_repaired_all_tests": repaired,
    }


def _make_run(tmp_path: Path):
    out, mem = tmp_path / "out", tmp_path / "mem"
    out.mkdir()
    mem.mkdir()
    V, NOOP, OVER = "valid_subtle_attack", "invalid_no_op_attack", "invalid_over_broken_attack"
    turns = [
        _turn(1, "P1", MUT1, V, "defender", repaired=CLEAN1, repaired_ok=True),            # C
        _turn(2, "P1", MUT1, V, "attacker", repaired="", cls_ok=False),                     # D1
        _turn(3, "P1", CLEAN1, NOOP, "rejected", skipped=True),                            # B1
        _turn(4, "P1", BAD1, OVER, "rejected", skipped=True),                              # B3
        _turn(5, "P1", "", NOOP, "rejected", skipped=True, llm_failed=True),               # A
        _turn(6, "P1", EQUIV1, NOOP, "rejected", skipped=True),                            # B2
        _turn(7, "P2", MUT2, V, "defender", repaired=CLEAN2, repaired_ok=True),            # C
    ]
    (out / "self_play_turns.jsonl").write_text("".join(json.dumps(t) + "\n" for t in turns))
    (out / "external_exams.json").write_text(json.dumps([{
        "after_turn": 0, "num_exam_problems": 5, "attacker_valid_subtle_rate": 60.0,
        "attacker_avg_broken_tests": 1.0, "defender_full_repair_rate": 80.0,
        "defender_classification_accuracy": 80.0, "defender_combined_score": 80.0,
        "cognee_knowledge_nodes": 0}]))
    eps = [
        _episode(1, "P1", "f", V, att_lesson="[CAUGHT SUBTLE ATTACK | AST: a] att1",
                 def_lesson="[VERIFIED REPAIR PATTERN | AST: a] fix1", repaired=True,
                 repair_diff="@@\n-    return x + 2\n+    return x + 1"),
        # leak: attacker-style text stored in a defender_lesson field
        _episode(2, "P1", "f", V, att_lesson="[CAUGHT SUBTLE ATTACK | AST: a] att2", def_lesson=ATT_TAG),
        _episode(3, "P1", "f", NOOP, att_lesson="[FAILED ATTACK — NO-OP | AST: a] att3", skipped=True),
        _episode(4, "P1", "f", OVER, att_lesson="[FAILED ATTACK — OVER-BROKEN | AST: a] att4", skipped=True),
        _episode(6, "P1", "f", NOOP, att_lesson="[FAILED ATTACK — NO-OP | AST: a] att6", skipped=True),
        _episode(7, "P2", "g", V, att_lesson="[CAUGHT SUBTLE ATTACK | AST: b] att7",
                 def_lesson="[VERIFIED REPAIR PATTERN | AST: b] fix7", repaired=True),
    ]
    (mem / "cognee_portable_graph.json").write_text(json.dumps({
        "schema_version": "ares-memory-portable-3.0", "episodes": eps, "nodes": {}, "edges": [],
        "attacker_strategy_stats": {}, "defender_repair_knowledge": {},
        "attacker_in_context": [e["attacker_lesson"] for e in eps][-6:],
        "defender_in_context": [e["defender_lesson"] for e in eps
                                if e["defender_lesson"] and not e["defender_skipped"]][-6:],
    }))
    return out, mem


def test_part1_counts_and_part2_checks(tmp_path: Path) -> None:
    out, mem = _make_run(tmp_path)
    problems = [_problem("P1", "f", CLEAN1), _problem("P2", "g", CLEAN2)]
    rep, res = analyze_run.analyze(out, mem, problems, k=4, window=6)
    ov = res["part1"]["overall"]
    assert dict(ov) == {"C": 2, "D1": 1, "B1": 1, "B3": 1, "A": 1, "B2": 1}
    assert res["part1"]["n_defended"] == 3
    assert res["part1"]["wrong_diag_in_d"] == 1
    assert res["part1"]["noop_copies"] == 1 and res["part1"]["noop_total"] == 2

    p2 = res["part2"]
    # LLM-failed turn 5 wrote no episode; rejected turns wrote an attacker lesson but no defender lesson
    rows = {r["cat"][:2]: r for r in p2["write_rows"]}
    assert rows["A "]["episodes"] == 0
    for key in ("B1", "B2", "B3"):
        assert rows[key]["episodes"] == 1 and rows[key]["att_lesson"] == 1 and rows[key]["def_lesson"] == 0
    # cross-role leak: stored once, and retrieved by the defender on turn 7
    assert len(p2["static_leak_def_field"]) == 1 and len(p2["static_leak_att_field"]) == 0
    assert any(t == 7 for t, _ in p2["def_leaks"])
    assert p2["att_leaks"] == []
    assert p2["store"]["att_items"] == 6 and p2["store"]["def_items"] == 3
    assert p2["recon_ok"]["att_tail_matches_bundle"]


def test_report_written_and_run_dir_untouched(tmp_path: Path) -> None:
    out, mem = _make_run(tmp_path)
    before = {p.name: p.read_bytes() for d in (out, mem) for p in d.iterdir()}
    problems = [_problem("P1", "f", CLEAN1), _problem("P2", "g", CLEAN2)]
    rep, _ = analyze_run.analyze(out, mem, problems)
    md = rep.markdown()
    assert "Part 1" in md and "Contamination checks" in md
    after = {p.name: p.read_bytes() for d in (out, mem) for p in d.iterdir()}
    assert before == after  # analyze() never writes into the run/memory dirs
