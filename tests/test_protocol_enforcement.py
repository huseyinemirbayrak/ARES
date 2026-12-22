"""Tests for the mandatory standard protocol: T0 baseline exam -> 100 turns -> T100 final exam."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ares.agents.attacker import AttackerAgent
from ares.agents.defender import DefenderAgent
from ares.agents.llm_client import LocalLLMClient
from ares.cli import _problems_sha256, build_parser, load_game_config, main as cli_main
from ares.datasets.loader import load_problems
from ares.memory.cognee_memory import CogneeMemoryManager
from ares.models import (
    AttackerOutput,
    DefenderOutput,
    ExamResult,
    RefereeVerdict,
    SuiteExecutionResult,
)
from ares.orchestrator.langgraph_engine import (
    ARESLangGraphOrchestrator,
    STANDARD_EXAM_INTERVAL,
    STANDARD_EXAM_TURNS,
    STANDARD_PROTOCOL_ID,
    STANDARD_TURNS,
)
from ares.referee.deterministic_referee import DeterministicReferee

REPO = Path(__file__).resolve().parents[1]


class _FastReferee(DeterministicReferee):
    """Instant stub referee so a 100-turn protocol-order test runs in milliseconds."""

    def execute_test_suite(self, code: str, test_cases: list[Any]) -> SuiteExecutionResult:
        return SuiteExecutionResult(
            syntax_valid=True,
            timed_out=False,
            total_tests=len(test_cases),
            passed_count=max(0, len(test_cases) - 1),
            failed_count=min(1, len(test_cases)),
            passed_test_ids=[tc.test_id for tc in test_cases[1:]],
            failed_test_ids=[tc.test_id for tc in test_cases[:1]],
        )

    def evaluate_turn(
        self,
        turn_id: int,
        problem: Any,
        attacker_output: AttackerOutput,
        defender_output: DefenderOutput,
        attacker_suite: SuiteExecutionResult | None = None,
    ) -> RefereeVerdict:
        suite = attacker_suite or self.execute_test_suite(attacker_output.mutated_code, problem.test_cases)
        return RefereeVerdict(
            turn_id=turn_id,
            problem_id=problem.problem_id,
            attack_validity="valid_subtle_attack",
            attacker_suite_result=suite,
            defender_suite_result=suite,
            attacker_reward=0.25,
            defender_reward=1.0,
            defense_repaired_all_tests=True,
            classification_correct=True,
            ground_truth_defect=attacker_output.injected_defect_type,
            defender_predicted_defect=defender_output.predicted_defect_type,
            attacker_feedback="ok",
            defender_feedback="ok",
            winner="defender",
            defender_skipped=False,
        )


def _fast_orch(
    tmp_path: Path,
    events: list[tuple[str, int]] | None = None,
    stop_at: int | None = None,
) -> ARESLangGraphOrchestrator:
    llm = LocalLLMClient(mode="adaptive_local")
    problems = load_problems(exam=False)[:4]
    exam_problems = load_problems(exam=True)[:2]
    log = events if events is not None else []

    def on_turn(rec: Any) -> None:
        log.append(("turn", rec.turn_id))
        if stop_at is not None and rec.turn_id == stop_at:
            orch.request_stop()

    orch = ARESLangGraphOrchestrator(
        problems=problems,
        exam_problems=exam_problems,
        attacker=AttackerAgent(llm_client=llm, blind_mode=True),
        defender=DefenderAgent(llm_client=llm, blind_mode=True),
        referee=_FastReferee(min_broken_tests=1, max_broken_tests=2),
        memory=CogneeMemoryManager(store_dir=tmp_path / "mem", backend="local_graph"),
        output_dir=tmp_path / "out",
        on_turn_complete=on_turn,
        on_exam_start=lambda t, _: log.append(("exam_start", t)),
        on_exam_complete=lambda ex: log.append(("exam_end", ex.after_turn)),
    )

    def fake_exam(after_turn: int, **_: Any) -> ExamResult:
        return ExamResult(
            exam_id=f"EXAM_TURN_{after_turn:03d}",
            after_turn=after_turn,
            num_exam_problems=len(exam_problems),
            attacker_valid_subtle_rate=50.0,
            attacker_avg_broken_tests=1.0,
            defender_full_repair_rate=50.0,
            defender_classification_accuracy=50.0,
            defender_combined_score=50.0,
            attacker_elo=1200.0,
            defender_elo=1200.0,
            cognee_knowledge_nodes=len(orch.memory.nodes),
        )

    orch.exam_evaluator.run_exam = fake_exam  # type: ignore[method-assign]
    return orch


def _seed_valid_resume_run(out: Path, mem: Path, *, exam_turns: list[int]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    mem.mkdir(parents=True, exist_ok=True)
    (out / "self_play_turns.jsonl").write_text(
        json.dumps(
            {
                "turn_id": 1,
                "problem_id": "MLCQ-TD-001",
                "attacker_elo_after": 1190.0,
                "defender_elo_after": 1210.0,
                "verdict": {
                    "winner": "defender",
                    "defender_skipped": False,
                    "attacker_llm_failed": False,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    exams = [
        {
            "exam_id": f"EXAM_TURN_{t:03d}",
            "after_turn": t,
            "num_exam_problems": 2,
            "attacker_valid_subtle_rate": 0.0,
            "attacker_avg_broken_tests": 0.0,
            "defender_full_repair_rate": 0.0,
            "defender_classification_accuracy": 0.0,
            "defender_combined_score": 0.0,
            "attacker_elo": 1200.0,
            "defender_elo": 1200.0,
            "cognee_knowledge_nodes": 0,
        }
        for t in exam_turns
    ]
    (out / "external_exams.json").write_text(json.dumps(exams), encoding="utf-8")
    (out / "progress.json").write_text(
        json.dumps(
            {
                "protocol": STANDARD_PROTOCOL_ID,
                "memory_mode": "on",
                "max_turns": STANDARD_TURNS,
                "exam_interval": STANDARD_EXAM_INTERVAL,
                "turns_done": 1,
                "status": "stopped",
            }
        ),
        encoding="utf-8",
    )


def test_defaults_match_standard_protocol() -> None:
    cfg = load_game_config()
    sp = cfg["self_play"]
    assert sp["default_turns"] == STANDARD_TURNS == 100
    assert sp["exam_interval"] == STANDARD_EXAM_INTERVAL == 100
    assert sp["run_baseline_exam"] is True
    args = build_parser(cfg).parse_args([])
    assert args.turns == 100
    assert args.exam_interval == 100


@pytest.mark.parametrize(
    "extra",
    [
        ["--turns", "25"],
        ["--turns", "10"],
        ["--exam-interval", "0"],
        ["--exam-interval", "25"],
        ["--exam-interval", "50"],
    ],
)
def test_cli_rejects_non_standard_turns_or_exam_interval(tmp_path: Path, extra: list[str]) -> None:
    mem_dir = tmp_path / "mem"
    mem_dir.mkdir()
    sentinel = mem_dir / "keep.txt"
    sentinel.write_text("untouched", encoding="utf-8")

    rc = cli_main(
        [
            "--llm-mode", "adaptive_local",
            "--fresh-memory",
            "--output-dir", str(tmp_path / "out"),
            "--memory-dir", str(mem_dir),
            *extra,
        ]
    )
    assert rc == 2
    # Must fail before touching --memory-dir even with --fresh-memory
    assert sentinel.exists()


@pytest.mark.parametrize(
    "yaml_body",
    [
        "self_play:\n  default_turns: 100\n  exam_interval: 100\n  run_baseline_exam: false\n",
        "self_play:\n  default_turns: 25\n  exam_interval: 100\n  run_baseline_exam: true\n",
        "self_play:\n  default_turns: 100\n  exam_interval: 25\n  run_baseline_exam: true\n",
    ],
)
def test_cli_rejects_custom_config_violating_protocol(tmp_path: Path, yaml_body: str) -> None:
    bad_cfg = tmp_path / "bad_config.yaml"
    bad_cfg.write_text(yaml_body, encoding="utf-8")
    rc = cli_main(
        [
            "--config", str(bad_cfg),
            "--llm-mode", "adaptive_local",
            "--output-dir", str(tmp_path / "out"),
            "--memory-dir", str(tmp_path / "mem"),
        ]
    )
    assert rc == 2


def test_cli_rejects_non_fresh_non_empty_memory(tmp_path: Path) -> None:
    mem_dir = tmp_path / "mem"
    mem = CogneeMemoryManager(store_dir=mem_dir, backend="local_graph")
    mem.nodes["n1"] = {"node_id": "n1", "node_type": "test", "label": "test"}
    mem.export_portable_bundle()
    mem.close()

    rc = cli_main(
        [
            "--llm-mode", "adaptive_local",
            "--memory-backend", "local_graph",
            "--output-dir", str(tmp_path / "out"),
            "--memory-dir", str(mem_dir),
        ]
    )
    assert rc == 2


def test_cli_resume_rejects_missing_or_corrupt_or_non_standard_exams(tmp_path: Path) -> None:
    # 1. Missing external_exams.json
    out1, mem1 = tmp_path / "o1", tmp_path / "m1"
    _seed_valid_resume_run(out1, mem1, exam_turns=[0])
    (out1 / "external_exams.json").unlink()
    assert cli_main(["--resume", "--llm-mode", "adaptive_local", "--output-dir", str(out1), "--memory-dir", str(mem1)]) == 2

    # 2. Corrupt external_exams.json
    out2, mem2 = tmp_path / "o2", tmp_path / "m2"
    _seed_valid_resume_run(out2, mem2, exam_turns=[0])
    (out2 / "external_exams.json").write_text("{broken", encoding="utf-8")
    assert cli_main(["--resume", "--llm-mode", "adaptive_local", "--output-dir", str(out2), "--memory-dir", str(mem2)]) == 2

    # 3. Missing T0 baseline exam (only T50)
    out3, mem3 = tmp_path / "o3", tmp_path / "m3"
    _seed_valid_resume_run(out3, mem3, exam_turns=[50])
    assert cli_main(["--resume", "--llm-mode", "adaptive_local", "--output-dir", str(out3), "--memory-dir", str(mem3)]) == 2

    # 4. Intermediate non-standard exam (T0 and T50)
    out4, mem4 = tmp_path / "o4", tmp_path / "m4"
    _seed_valid_resume_run(out4, mem4, exam_turns=[0, 50])
    assert cli_main(["--resume", "--llm-mode", "adaptive_local", "--output-dir", str(out4), "--memory-dir", str(mem4)]) == 2


def test_cli_resume_rejects_manifest_mismatch(tmp_path: Path) -> None:
    out, mem = tmp_path / "o", tmp_path / "m"
    _seed_valid_resume_run(out, mem, exam_turns=[0])
    manifest = {
        "protocol": STANDARD_PROTOCOL_ID,
        "turns_requested": 100,
        "exam_interval": 100,
        "run_baseline_exam": True,
        "memory_mode": "on",
        "memory_backend": "local_graph",
        "attacker_model": "other-model:7b",
        "defender_model": "other-model:7b",
        "num_ctx": 8192,
        "strict_llm": False,
        "hide_test_results": True,
        "blind_attacker": False,
        "blind_defender": False,
        "dataset_sha256": _problems_sha256(load_problems(exam=False)),
        "exam_dataset_sha256": _problems_sha256(load_problems(path=REPO / "exam_small_5.json", exam=True)),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    rc = cli_main(
        [
            "--resume",
            "--llm-mode", "adaptive_local",
            "--memory-backend", "local_graph",
            "--exam-dataset", str(REPO / "exam_small_5.json"),
            "--attacker-model", "qwen2.5-coder:7b",
            "--defender-model", "qwen2.5-coder:7b",
            "--output-dir", str(out),
            "--memory-dir", str(mem),
        ]
    )
    assert rc == 2


def test_cli_utility_modes_still_work_without_protocol_error(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad_cfg.yaml"
    bad_cfg.write_text("self_play:\n  default_turns: 5\n  exam_interval: 0\n  run_baseline_exam: false\n", encoding="utf-8")
    rc = cli_main(["--config", str(bad_cfg), "--validate-dataset", str(REPO / "exam_small_5.json")])
    assert rc == 0


def test_orchestrator_strict_protocol_rejects_violations(tmp_path: Path) -> None:
    orch = _fast_orch(tmp_path)
    with pytest.raises(ValueError, match="run_baseline_exam"):
        orch.run_self_play(num_turns=100, exam_interval=100, run_baseline_exam=False, strict_protocol=True)
    with pytest.raises(ValueError, match="num_turns"):
        orch.run_self_play(num_turns=25, exam_interval=100, run_baseline_exam=True, strict_protocol=True)
    with pytest.raises(ValueError, match="exam_interval"):
        orch.run_self_play(num_turns=100, exam_interval=0, run_baseline_exam=True, strict_protocol=True)


def test_strict_protocol_runs_exact_order_t0_100_t100(tmp_path: Path) -> None:
    events: list[tuple[str, int]] = []
    orch = _fast_orch(tmp_path, events=events)
    # Plant a stale external_exams.json to confirm a new run wipes it before T0
    (tmp_path / "out" / "external_exams.json").write_text('[{"after_turn": 999}]', encoding="utf-8")

    sb = orch.run_self_play(num_turns=100, exam_interval=100, run_baseline_exam=True, strict_protocol=True)

    expected = (
        [("exam_start", 0), ("exam_end", 0)]
        + [("turn", t) for t in range(1, 101)]
        + [("exam_start", 100), ("exam_end", 100)]
    )
    assert events == expected
    assert sb["protocol"] == STANDARD_PROTOCOL_ID
    assert sb["expected_exam_turns"] == list(STANDARD_EXAM_TURNS)
    assert sb["completed_exam_turns"] == [0, 100]
    assert sb["protocol_complete"] is True
    prog = json.loads((tmp_path / "out" / "progress.json").read_text(encoding="utf-8"))
    assert prog["protocol_complete"] is True
    assert prog["completed_exam_turns"] == [0, 100]


def test_strict_protocol_early_stop_marks_incomplete_and_resume_completes(tmp_path: Path) -> None:
    events1: list[tuple[str, int]] = []
    orch1 = _fast_orch(tmp_path, events=events1, stop_at=10)
    sb1 = orch1.run_self_play(num_turns=100, exam_interval=100, run_baseline_exam=True, strict_protocol=True)
    assert sb1["stopped_early"] is True
    assert sb1["protocol_complete"] is False
    assert sb1["completed_exam_turns"] == [0]
    assert events1 == [("exam_start", 0), ("exam_end", 0)] + [("turn", t) for t in range(1, 11)]

    events2: list[tuple[str, int]] = []
    orch2 = _fast_orch(tmp_path, events=events2)
    sb2 = orch2.run_self_play(
        num_turns=100, exam_interval=100, run_baseline_exam=True, resume=True, strict_protocol=True
    )
    assert sb2["protocol_complete"] is True
    assert sb2["completed_exam_turns"] == [0, 100]
    assert events2 == [("turn", t) for t in range(11, 101)] + [("exam_start", 100), ("exam_end", 100)]


def test_strict_protocol_resume_runs_missing_final_t100_exam(tmp_path: Path) -> None:
    events1: list[tuple[str, int]] = []
    orch1 = _fast_orch(tmp_path, events=events1)
    # Simulate an interruption right after turn 100 saved but before T100 exam completed
    original_run_exam = orch1.exam_evaluator.run_exam

    def interrupt_t100(after_turn: int, **kw: Any) -> ExamResult:
        if after_turn == 100:
            raise KeyboardInterrupt("interrupted during T100")
        return original_run_exam(after_turn=after_turn, **kw)

    orch1.exam_evaluator.run_exam = interrupt_t100  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        orch1.run_self_play(num_turns=100, exam_interval=100, run_baseline_exam=True, strict_protocol=True)
    orch1.exam_evaluator.run_exam = original_run_exam  # type: ignore[method-assign]

    exams_after_crash = json.loads((tmp_path / "out" / "external_exams.json").read_text(encoding="utf-8"))
    assert [e["after_turn"] for e in exams_after_crash] == [0]

    events2: list[tuple[str, int]] = []
    orch2 = _fast_orch(tmp_path, events=events2)
    sb2 = orch2.run_self_play(
        num_turns=100, exam_interval=100, run_baseline_exam=True, resume=True, strict_protocol=True
    )
    assert events2 == [("exam_start", 100), ("exam_end", 100)]
    assert sb2["protocol_complete"] is True
    assert sb2["completed_exam_turns"] == [0, 100]
