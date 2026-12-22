"""`--memory-mode off` control runs: no retrieval into prompts, no memory writes (offline, no real LLM)."""

from __future__ import annotations

import json
from pathlib import Path

from ares.agents.attacker import AttackerAgent
from ares.agents.defender import DefenderAgent
from ares.agents.llm_client import LocalLLMClient
from ares.cli import main as cli_main
from ares.datasets.loader import load_problems
from ares.memory.cognee_memory import CogneeMemoryManager
from ares.orchestrator.langgraph_engine import ARESLangGraphOrchestrator
from ares.referee.deterministic_referee import DeterministicReferee

REPO = Path(__file__).resolve().parents[1]
EMPTY_MEMORY_LINE = "- No prior episodic memories recorded yet."


def _orch(tmp_path: Path, **mem_kw) -> tuple[ARESLangGraphOrchestrator, list[tuple[str, str]]]:
    """Orchestrator whose agents record every system prompt they build as (role, text)."""
    llm = LocalLLMClient(mode="adaptive_local")
    attacker = AttackerAgent(llm_client=llm, hide_test_results=True)
    defender = DefenderAgent(llm_client=llm, hide_test_results=True)
    prompts: list[tuple[str, str]] = []

    def spy(role, original):
        def wrapped(*args, **kwargs):
            system_prompt, user_prompt = original(*args, **kwargs)
            prompts.append((role, system_prompt))
            return system_prompt, user_prompt
        return wrapped

    attacker.build_prompts = spy("attacker", attacker.build_prompts)
    defender.build_prompts = spy("defender", defender.build_prompts)
    orch = ARESLangGraphOrchestrator(
        problems=load_problems(exam=False)[:4],
        exam_problems=load_problems(exam=True)[:2],
        attacker=attacker,
        defender=defender,
        referee=DeterministicReferee(min_broken_tests=1, max_broken_tests=2),
        memory=CogneeMemoryManager(store_dir=tmp_path / "mem", backend="local_graph", **mem_kw),
        output_dir=tmp_path / "out",
    )
    return orch, prompts


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _turns(out: Path) -> list[dict]:
    return [json.loads(x) for x in (out / "self_play_turns.jsonl").read_text().splitlines() if x]


# (a) off mode: no memory text ever reaches a prompt
def test_off_mode_injects_no_memory_into_prompts(tmp_path: Path) -> None:
    orch, prompts = _orch(tmp_path, memory_enabled=False)
    orch.run_self_play(num_turns=8, exam_interval=4)
    assert {role for role, _ in prompts} == {"attacker", "defender"}
    for _, text in prompts:
        assert EMPTY_MEMORY_LINE in text
    assert all(t["cognee_memory_ids"] == [] for t in _turns(tmp_path / "out"))


# (b) off mode: nothing is written to memory, but the (empty) store and all reports exist
def test_off_mode_writes_nothing_to_memory(tmp_path: Path) -> None:
    orch, _ = _orch(tmp_path, memory_enabled=False)
    sb = orch.run_self_play(num_turns=6, exam_interval=3)
    mem = orch.memory
    assert mem.episodes == [] and mem.nodes == {} and mem.edges == []
    assert mem.attacker_in_context == [] and mem.defender_in_context == []

    bundle = _json(tmp_path / "mem" / "cognee_portable_graph.json")
    assert bundle["summary"]["total_nodes"] == 0
    assert bundle["summary"]["total_episodes"] == 0

    out = tmp_path / "out"
    assert sb["memory_mode"] == "off"
    assert sb["memory_system"]["total_nodes"] == 0
    assert _json(out / "scoreboard_summary.json")["memory_mode"] == "off"
    assert _json(out / "progress.json")["memory_mode"] == "off"
    assert all(ex["cognee_knowledge_nodes"] == 0 for ex in sb["external_exams"])
    # Everything else still runs: turns, ELO, exams, reports
    assert sb["total_turns"] == 6 and len(sb["external_exams"]) >= 2
    for name in ("memory_learning_report.json", "pre_post_comparison.json", "external_exams.json"):
        assert (out / name).exists()


# (c) on mode (the default) keeps the old behaviour: memory is written and retrieved
def test_on_mode_is_default_and_unchanged(tmp_path: Path) -> None:
    orch, prompts = _orch(tmp_path)
    assert orch.memory.memory_enabled is True
    sb = orch.run_self_play(num_turns=8, exam_interval=4)
    assert sb["memory_mode"] == "on"
    assert _json(tmp_path / "out" / "progress.json")["memory_mode"] == "on"
    assert len(orch.memory.episodes) > 0 and len(orch.memory.nodes) > 0
    assert any(t["cognee_memory_ids"] for t in _turns(tmp_path / "out"))
    # Once something is learned, later prompts carry retrieved lessons
    assert any(EMPTY_MEMORY_LINE not in text for _, text in prompts)


def test_on_and_off_play_the_same_game_until_memory_matters(tmp_path: Path) -> None:
    """Turn 1 is a cold start in both modes, so it must be identical (same prompts, same verdict)."""
    on, on_prompts = _orch(tmp_path / "on")
    off, off_prompts = _orch(tmp_path / "off", memory_enabled=False)
    # Only prompts built during the turn (the end-of-run learning report previews later ones)
    in_turn: dict[str, int] = {}
    on.on_turn_complete = lambda rec: in_turn.setdefault("on", len(on_prompts))
    off.on_turn_complete = lambda rec: in_turn.setdefault("off", len(off_prompts))
    on.run_self_play(num_turns=1, exam_interval=0, run_baseline_exam=False)
    off.run_self_play(num_turns=1, exam_interval=0, run_baseline_exam=False)
    assert in_turn["on"] == in_turn["off"] > 0
    assert on_prompts[: in_turn["on"]] == off_prompts[: in_turn["off"]]
    t_on, t_off = _turns(tmp_path / "on" / "out")[0], _turns(tmp_path / "off" / "out")[0]
    assert t_on["verdict"]["winner"] == t_off["verdict"]["winner"]
    assert t_on["attacker_output"]["mutated_code"] == t_off["attacker_output"]["mutated_code"]


# (d) --resume works in off mode (CLI end to end)
def _cli(tmp_path: Path, *extra: str) -> int:
    return cli_main(
        [
            "--llm-mode", "adaptive_local",
            "--memory-backend", "local_graph",
            "--exam-dataset", str(REPO / "exam_small_5.json"),
            "--exam-interval", "0",
            "--no-save-generated-bugs",
            "--output-dir", str(tmp_path / "o"),
            "--memory-dir", str(tmp_path / "m"),
            *extra,
        ]
    )


def test_cli_resume_in_off_mode(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("ares.cli.ENFORCE_STANDARD_PROTOCOL", False)
    assert _cli(tmp_path, "--turns", "2", "--memory-mode", "off", "--fresh-memory") == 0
    assert _json(tmp_path / "o" / "progress.json")["memory_mode"] == "off"

    assert _cli(tmp_path, "--turns", "4", "--memory-mode", "off", "--resume") == 0
    assert [t["turn_id"] for t in _turns(tmp_path / "o")] == [1, 2, 3, 4]
    prog = _json(tmp_path / "o" / "progress.json")
    assert prog["memory_mode"] == "off" and prog["status"] == "finished"
    sb = _json(tmp_path / "o" / "scoreboard_summary.json")
    assert sb["memory_mode"] == "off" and sb["memory_system"]["total_nodes"] == 0
    assert _json(tmp_path / "m" / "cognee_portable_graph.json")["summary"]["total_nodes"] == 0


def test_cli_refuses_to_resume_with_other_memory_mode(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("ares.cli.ENFORCE_STANDARD_PROTOCOL", False)
    assert _cli(tmp_path, "--turns", "1", "--memory-mode", "off", "--fresh-memory") == 0
    assert _cli(tmp_path, "--turns", "2", "--memory-mode", "on", "--resume") == 2
    assert len(_turns(tmp_path / "o")) == 1


def test_cli_off_mode_refuses_non_empty_store(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("ares.cli.ENFORCE_STANDARD_PROTOCOL", False)
    assert _cli(tmp_path, "--turns", "2", "--fresh-memory") == 0  # on mode fills the store
    assert _cli(tmp_path, "--turns", "2", "--memory-mode", "off") == 2
    # --fresh-memory clears it, so the control run can start
    assert _cli(tmp_path, "--turns", "1", "--memory-mode", "off", "--fresh-memory") == 0
