"""Synthetic-data tests for scripts/bootstrap_report.py (read-only exam statistics, no LLM)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "bootstrap_report", Path(__file__).resolve().parent.parent / "scripts" / "bootstrap_report.py"
)
br = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(br)

FIELDS = [m[2] for m in br.METRICS]


def _exam(turn: int, solved: list[int], n: int = 40) -> dict:
    """Exam where problem i passes every metric iff solved[i] == 1."""
    rows = [{"problem_id": f"P{i:03d}", **{f: bool(solved[i]) for f in FIELDS}} for i in range(n)]
    return {"after_turn": turn, "per_problem_details": rows}


def _run(tmp: Path, name: str, exams: list[dict]) -> Path:
    d = tmp / name
    d.mkdir(parents=True)
    (d / "external_exams.json").write_text(json.dumps(exams), encoding="utf-8")
    return d


BASE = [1 if i % 2 else 0 for i in range(40)]           # 20/40 solved
IMPROVED = [1 if (i % 2 or i < 16) else 0 for i in range(40)]  # +8 gains, 0 losses


def test_same_seed_same_result_and_seed_matters(tmp_path: Path) -> None:
    run = _run(tmp_path, "a", [_exam(0, BASE), _exam(100, IMPROVED)])
    noisy = [1 - BASE[i] if i < 10 else BASE[i] for i in range(40)]
    ctrl = _run(tmp_path, "b", [_exam(0, BASE), _exam(100, noisy)])
    outs = []
    for k, seed in enumerate((7, 7, 8)):
        out = tmp_path / f"r{k}.md"
        assert br.main(["--runs", f"on={run}", f"off={ctrl}", "--seed", str(seed), "--resamples", "500", "--out", str(out)]) == 0
        outs.append(out.read_text(encoding="utf-8"))
    assert outs[0] == outs[1]
    assert outs[0] != outs[2]


def test_no_difference_interval_contains_zero(tmp_path: Path) -> None:
    run = _run(tmp_path, "same", [_exam(0, BASE), _exam(100, BASE)])
    m = br.analyze({"same": run}, seed=1, resamples=500)["runs"][0]["metrics"]["full_repair"]
    assert m["diff_pct"] == 0.0 and m["ci"] == (0.0, 0.0)
    assert m["gains"] == m["losses"] == 0 and m["mcnemar_p"] == 1.0
    assert m["verdict"] == "kanıtlanamadı"


def test_balanced_flips_interval_contains_zero(tmp_path: Path) -> None:
    # 5 problems gained, 5 lost: no net change
    after = list(BASE)
    for i in range(0, 10, 2):
        after[i] = 1  # gains (were 0)
    for i in range(1, 11, 2):
        after[i] = 0  # losses (were 1)
    run = _run(tmp_path, "flip", [_exam(0, BASE), _exam(100, after)])
    m = br.analyze({"flip": run}, seed=3, resamples=2000)["runs"][0]["metrics"]["classification"]
    assert (m["gains"], m["losses"]) == (5, 5)
    assert m["ci"][0] < 0 < m["ci"][1]
    assert m["verdict"] == "kanıtlanamadı" and m["mcnemar_p"] == 1.0


def test_two_and_three_exam_inputs(tmp_path: Path) -> None:
    two = _run(tmp_path, "two", [_exam(100, IMPROVED), _exam(0, BASE)])  # unsorted on purpose
    three = _run(tmp_path, "three", [_exam(0, BASE), _exam(50, [0] * 40), _exam(100, IMPROVED)])
    res = br.analyze({"on": two, "off": three}, seed=42, resamples=300)
    r2, r3 = res["runs"]
    assert r2["checkpoints"] == [0, 100] and r3["checkpoints"] == [0, 50, 100]
    for r in (r2, r3):  # the middle exam is ignored: first vs last only
        assert (r["first_turn"], r["last_turn"]) == (0, 100)
        assert r["metrics"]["full_repair"]["diff_pct"] == pytest.approx(20.0)
    md, mismatches = br.render_markdown(res)
    assert "T0, T100 (T50 yok)" in md and "T0, T50, T100" in md
    assert mismatches == []
    # identical changes in both runs: difference-in-differences is exactly zero
    did = res["did"][0]
    assert (did["treat"], did["ctrl"]) == ("on", "off")
    assert did["metrics"]["full_repair"]["did"] == 0.0


def test_clear_improvement_is_significant(tmp_path: Path) -> None:
    run = _run(tmp_path, "up", [_exam(0, BASE), _exam(100, IMPROVED)])
    m = br.analyze({"up": run}, seed=42, resamples=2000)["runs"][0]["metrics"]["attacker_valid"]
    assert (m["gains"], m["losses"]) == (8, 0)
    assert m["ci"][0] > 0 and m["verdict"] == "anlamlı"
    assert m["mcnemar_p"] == pytest.approx(2 / 2**8)


def test_mcnemar_exact_values() -> None:
    assert br.mcnemar_exact(0, 0) == 1.0
    assert br.mcnemar_exact(6, 2) == pytest.approx(0.2890625)
    assert br.mcnemar_exact(0, 4) == pytest.approx(0.125)


def test_single_exam_is_a_clear_error(tmp_path: Path) -> None:
    run = _run(tmp_path, "one", [_exam(0, BASE)])
    with pytest.raises(SystemExit):
        br.analyze({"one": run})


def test_report_mismatch_is_flagged(tmp_path: Path) -> None:
    on = _run(tmp_path, "on", [_exam(0, BASE), _exam(100, IMPROVED)])
    off = _run(tmp_path, "off", [_exam(0, BASE), _exam(100, BASE)])
    report = tmp_path / "old.md"
    report.write_text(
        "| Metric | ON T0 | OFF T0 | ON T100 | OFF T100 |\n|---|---|---|---|---|\n"
        "| Defender full repair (%) | 50.0 | 50.0 | 99.0 | 50.0 |\n\n"
        "| Transition | Memory ON | Memory OFF |\n|---|---|---|\n| gained | 8 | 0 |\n| regressed | 0 | 0 |\n",
        encoding="utf-8",
    )
    res = br.analyze({"on": on, "off": off}, seed=1, resamples=200)
    md, mismatches = br.render_markdown(res, report)
    assert len(mismatches) == 1 and "Tam onarım ON T100" in mismatches[0]
    assert "## TUTARSIZLIK" in md
