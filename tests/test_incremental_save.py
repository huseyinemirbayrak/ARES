"""Per-turn saving, graceful stop and resume (offline `adaptive_local` mode, no real LLM)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ares.agents.attacker import AttackerAgent
from ares.agents.defender import DefenderAgent
from ares.agents.llm_client import LocalLLMClient
from ares.cli import main as cli_main
from ares.datasets.loader import load_problems
from ares.memory.cognee_memory import CogneeMemoryManager
from ares.orchestrator.langgraph_engine import ARESLangGraphOrchestrator
from ares.referee.deterministic_referee import DeterministicReferee


def _orch(tmp_path: Path, on_turn=None, **kw) -> ARESLangGraphOrchestrator:
    llm = LocalLLMClient(mode="adaptive_local")
    return ARESLangGraphOrchestrator(
        problems=load_problems(exam=False)[:4],
        exam_problems=load_problems(exam=True)[:2],
        attacker=AttackerAgent(llm_client=llm, blind_mode=True),
        defender=DefenderAgent(llm_client=llm, blind_mode=True),
        referee=DeterministicReferee(min_broken_tests=1, max_broken_tests=2),
        memory=CogneeMemoryManager(store_dir=tmp_path / "mem", backend="local_graph"),
        output_dir=tmp_path / "out",
        on_turn_complete=on_turn,
        **kw,
    )


def _lines(tmp_path: Path) -> list[dict]:
    text = (tmp_path / "out" / "self_play_turns.jsonl").read_text(encoding="utf-8")
    return [json.loads(x) for x in text.splitlines()]


def _progress(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "out" / "progress.json").read_text(encoding="utf-8"))


def test_full_run_saves_every_turn_and_finishes(tmp_path: Path) -> None:
    sb = _orch(tmp_path).run_self_play(num_turns=6, exam_interval=3)
    assert len(_lines(tmp_path)) == 6
    prog = _progress(tmp_path)
    assert prog["status"] == "finished"
    assert prog["turns_done"] == 6 and prog["max_turns"] == 6
    assert sb["stopped_early"] is False
    assert len(json.loads((tmp_path / "out" / "external_exams.json").read_text())) >= 2


def test_stop_file_stops_at_turn_boundary(tmp_path: Path) -> None:
    stop = tmp_path / "out" / "STOP"

    def hook(rec) -> None:
        if rec.turn_id == 3:
            stop.write_text("")

    sb = _orch(tmp_path, on_turn=hook).run_self_play(num_turns=8, exam_interval=4)
    assert len(_lines(tmp_path)) == 3
    assert _progress(tmp_path)["status"] == "stopped"
    assert not stop.exists()
    assert sb["stopped_early"] is True
    for name in ("scoreboard_summary.json", "memory_learning_report.json", "pre_post_comparison.json"):
        assert (tmp_path / "out" / name).exists()
    assert "note" in json.loads((tmp_path / "out" / "pre_post_comparison.json").read_text())
    assert (tmp_path / "mem" / "cognee_portable_graph.json").exists()


def test_stop_request_flag_stops(tmp_path: Path) -> None:
    holder: dict = {}

    def hook(rec) -> None:
        if rec.turn_id == 2:
            holder["o"].request_stop()

    holder["o"] = _orch(tmp_path, on_turn=hook)
    holder["o"].run_self_play(num_turns=6, exam_interval=0)
    assert len(_lines(tmp_path)) == 2


def test_crash_after_turn_4_has_4_lines(tmp_path: Path, monkeypatch) -> None:
    orch = _orch(tmp_path)
    original = orch._save_turn

    def save_then_crash(rec, state):
        original(rec, state)
        if rec["turn_id"] == 4:
            raise RuntimeError("crash after turn 4")

    monkeypatch.setattr(orch, "_save_turn", save_then_crash)
    with pytest.raises(RuntimeError):
        orch.run_self_play(num_turns=8, exam_interval=0)
    assert len(_lines(tmp_path)) == 4
    assert _progress(tmp_path)["turns_done"] == 4


def test_resume_after_stop_continues_to_total(tmp_path: Path) -> None:
    stop = tmp_path / "out" / "STOP"

    def hook(rec) -> None:
        if rec.turn_id == 3:
            stop.write_text("")

    _orch(tmp_path, on_turn=hook).run_self_play(num_turns=6, exam_interval=0)
    before = _lines(tmp_path)
    assert len(before) == 3

    sb = _orch(tmp_path).run_self_play(num_turns=6, exam_interval=0, resume=True)
    after = _lines(tmp_path)
    assert [t["turn_id"] for t in after] == [1, 2, 3, 4, 5, 6]
    assert after[:3] == before
    # ELO continuity: turn 4 starts from turn 3's ratings (rejection only moves attacker/defender slightly)
    assert abs(after[3]["attacker_elo_after"] - before[-1]["attacker_elo_after"]) < 40
    assert sb["total_turns"] == 6 and sb["stopped_early"] is False
    assert _progress(tmp_path)["status"] == "finished"
    # baseline exam reused, not rerun
    assert len(json.loads((tmp_path / "out" / "external_exams.json").read_text())) == 1


def test_resume_without_previous_run_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _orch(tmp_path).run_self_play(num_turns=3, resume=True)


def test_cli_refuses_resume_with_fresh_memory(tmp_path: Path) -> None:
    rc = cli_main(
        ["--resume", "--fresh-memory", "--llm-mode", "adaptive_local",
         "--output-dir", str(tmp_path / "o"), "--memory-dir", str(tmp_path / "m")]
    )
    assert rc == 2


def test_cli_resume_without_previous_run_exits(tmp_path: Path) -> None:
    rc = cli_main(
        ["--resume", "--llm-mode", "adaptive_local",
         "--output-dir", str(tmp_path / "o"), "--memory-dir", str(tmp_path / "m")]
    )
    assert rc == 1
