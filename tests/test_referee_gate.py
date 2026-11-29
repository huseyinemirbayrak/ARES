"""Referee gate: only attacks that break 1-2 tests reach the Defender."""

from __future__ import annotations

from pathlib import Path

from ares.agents.defender import DefenderAgent
from ares.agents.llm_client import LocalLLMClient
from ares.datasets.loader import load_problems
from ares.memory.cognee_memory import CogneeMemoryManager
from ares.models import AttackerOutput, CodeProblem
from ares.orchestrator.langgraph_engine import ARESLangGraphOrchestrator
from ares.referee.deterministic_referee import DeterministicReferee


class _ScriptedAttacker:
    """Returns a pre-scripted mutation per turn (no LLM)."""

    def __init__(self, codes: list[str], llm_no_output: list[bool] | None = None) -> None:
        self.codes = codes
        self.llm_no_output = llm_no_output or [False] * len(codes)
        self.calls = 0
        self.blind_mode = False
        self.hide_test_results = False
        self.llm_client = LocalLLMClient(mode="adaptive_local")

    def attack(self, problem: CodeProblem, memory, turn_id: int = 1, memories=None) -> AttackerOutput:
        idx = self.calls % len(self.codes)
        code = self.codes[idx]
        self.calls += 1
        return AttackerOutput(
            mutated_code=code,
            injected_defect_type="off_by_one_boundary",
            targeted_edge_case="scripted",
            attack_strategy=f"scripted-{self.calls}",
            expected_failing_tests=1,
            explanation="scripted test attack",
            used_llm=self.llm_no_output[idx],
            llm_no_output=self.llm_no_output[idx],
        )


class _CountingDefender(DefenderAgent):
    def __init__(self) -> None:
        super().__init__(llm_client=LocalLLMClient(mode="adaptive_local"))
        self.calls = 0

    def defend(self, *args, **kwargs):
        self.calls += 1
        return super().defend(*args, **kwargs)


def _valid_mutation(problem: CodeProblem, referee: DeterministicReferee) -> str:
    for cand in problem.candidate_mutations:
        suite = referee.execute_test_suite(cand.mutated_code, problem.test_cases)
        if referee.classify_attack_validity(suite) == "valid_subtle_attack":
            return cand.mutated_code
    raise AssertionError("no valid candidate mutation in fixture problem")


def _make(tmp_path: Path, codes: list[str], problem: CodeProblem, llm_no_output=None):
    referee = DeterministicReferee(min_broken_tests=1, max_broken_tests=2)
    attacker = _ScriptedAttacker(codes, llm_no_output)
    defender = _CountingDefender()
    memory = CogneeMemoryManager(store_dir=tmp_path / "mem", backend="local_graph")
    orch = ARESLangGraphOrchestrator(
        problems=[problem],
        exam_problems=[],
        attacker=attacker,  # type: ignore[arg-type]
        defender=defender,
        referee=referee,
        memory=memory,
        output_dir=tmp_path / "out",
    )
    return orch, attacker, defender, memory, referee


def test_noop_and_over_broken_attacks_never_reach_defender(tmp_path: Path) -> None:
    problem = load_problems(exam=False)[0]
    over_broken = f"def {problem.function_name}(*args, **kwargs):\n    return None\n"
    orch, attacker, defender, memory, _ = _make(
        tmp_path, [problem.clean_code, over_broken], problem
    )

    scoreboard = orch.run_self_play(num_turns=2, exam_interval=0, run_baseline_exam=False)

    assert attacker.calls == 2
    assert defender.calls == 0, "Defender must never see a rejected attack"
    assert scoreboard["rejected_attacks"] == 2
    assert scoreboard["defended_turns"] == 0
    assert scoreboard["attacker_wins"] == scoreboard["defender_wins"] == scoreboard["draws"] == 0
    # Rejected turns: one-sided Attacker ELO loss, Defender rating untouched
    assert scoreboard["attacker_final_elo"] < 1200.0
    assert scoreboard["defender_final_elo"] == 1200.0
    elos = [t["attacker_elo_after"] for t in orch._turn_records]
    assert elos[1] < elos[0] < 1200.0

    turns = orch._turn_records
    assert [t["verdict"]["attack_validity"] for t in turns] == [
        "invalid_no_op_attack",
        "invalid_over_broken_attack",
    ]
    for t in turns:
        assert t["verdict"]["defender_skipped"] is True
        assert t["verdict"]["winner"] == "rejected"
        assert t["verdict"]["attacker_reward"] < 0
        assert t["verdict"]["defender_reward"] == 0.0
        assert t["defender_output"]["skipped"] is True
        assert t["verdict"]["defender_predicted_defect"] is None

    # Defender learns nothing; Attacker still gets its failure lessons
    assert memory.defender_repair_knowledge == {}
    assert memory.defender_in_context == []
    assert memory.retrieve_defender_memories(problem, problem.clean_code, []) == []
    assert len(memory.attacker_in_context) == 2
    assert all("FAILED ATTACK" in lesson for lesson in memory.attacker_in_context)


def test_valid_attack_still_reaches_defender_and_is_scored(tmp_path: Path) -> None:
    problem = load_problems(exam=False)[0]
    referee = DeterministicReferee(min_broken_tests=1, max_broken_tests=2)
    valid = _valid_mutation(problem, referee)
    orch, _, defender, memory, _ = _make(tmp_path, [problem.clean_code, valid], problem)

    scoreboard = orch.run_self_play(num_turns=2, exam_interval=0, run_baseline_exam=False)

    assert defender.calls == 1
    assert scoreboard["rejected_attacks"] == 1
    assert scoreboard["defended_turns"] == 1
    turns = orch._turn_records
    assert turns[0]["verdict"]["defender_skipped"] is True
    assert turns[1]["verdict"]["defender_skipped"] is False
    assert turns[1]["verdict"]["winner"] in ("attacker", "defender")
    # Only the defended turn produces Defender memory
    assert len(memory.defender_in_context) == 1
    assert memory.retrieve_defender_memories(problem, valid, [])


def test_legacy_noop_episodes_are_not_retrieved_for_defender(tmp_path: Path) -> None:
    problem = load_problems(exam=False)[0]
    memory = CogneeMemoryManager(store_dir=tmp_path / "mem", backend="local_graph")
    memory.episodes.append(
        {
            "episode_id": "legacy_noop",
            "problem_id": problem.problem_id,
            "function_name": problem.function_name,
            "ast_features": [],
            "attack_validity": "invalid_no_op_attack",
            "defense_repaired_all_tests": True,
            "injected_defect_type": "clean",
            "repair_diff": "",
            "defender_lesson": "[VERIFIED REPAIR PATTERN | Defect: clean] legacy",
        }
    )
    assert memory.retrieve_defender_memories(problem, problem.clean_code, []) == []


def test_legacy_bundle_defender_in_context_is_filtered(tmp_path: Path) -> None:
    """A pre-gate bundle's no-op 'clean' in-context lessons must not reach the Defender prompt."""
    problem = load_problems(exam=False)[0]
    referee = DeterministicReferee(min_broken_tests=1, max_broken_tests=2)
    valid = _valid_mutation(problem, referee)

    clean_lesson = "[VERIFIED REPAIR PATTERN | AST: x | Defect: clean] Successfully passed all unit tests."
    failed_clean = "[FAILED REPAIR REFLEXION | AST: x | Actual Defect: clean] the input code was actually CLEAN"
    over_broken_lesson = "[FAILED REPAIR REFLEXION | AST: x | Actual Defect: off_by_one_boundary] over-broken turn"
    good_lesson = "[VERIFIED REPAIR PATTERN | AST: x | Defect: off_by_one_boundary] real repair"

    src = CogneeMemoryManager(store_dir=tmp_path / "src", backend="local_graph", auto_export=False)
    src.episodes = [
        {"episode_id": "e1", "attack_validity": "invalid_no_op_attack", "defender_lesson": clean_lesson},
        {"episode_id": "e2", "attack_validity": "invalid_over_broken_attack", "defender_lesson": over_broken_lesson},
        {"episode_id": "e3", "attack_validity": "valid_subtle_attack", "defender_lesson": good_lesson,
         "problem_id": "other", "function_name": "other", "ast_features": []},
    ]
    src.defender_in_context = [good_lesson, clean_lesson, failed_clean, over_broken_lesson]
    bundle = tmp_path / "legacy_bundle.json"
    src.export_portable_bundle(bundle)

    for mode in ("replace", "merge"):
        dst = CogneeMemoryManager(store_dir=tmp_path / f"dst_{mode}", backend="local_graph", auto_export=False)
        dst.import_portable_bundle(bundle, mode=mode)
        assert dst.defender_in_context == [good_lesson]
        mems = dst.retrieve_defender_memories(problem, valid, [])
        assert clean_lesson not in mems and failed_clean not in mems and over_broken_lesson not in mems
        assert good_lesson in mems

    # Even if the in-context buffer is set directly, retrieval still filters it
    dst.defender_in_context = [clean_lesson, over_broken_lesson]
    assert dst.retrieve_defender_memories(problem, valid, []) == [good_lesson]


def test_syntax_error_attack_is_rejected_before_defender(tmp_path: Path) -> None:
    problem = load_problems(exam=False)[0]
    broken_syntax = f"def {problem.function_name}(:\n    return\n"
    orch, _, defender, memory, _ = _make(tmp_path, [broken_syntax], problem)

    scoreboard = orch.run_self_play(num_turns=1, exam_interval=0, run_baseline_exam=False)

    assert defender.calls == 0
    verdict = orch._turn_records[0]["verdict"]
    assert verdict["attack_validity"] == "invalid_syntax_or_timeout"
    assert verdict["defender_skipped"] is True
    assert verdict["attacker_reward"] < 0
    assert scoreboard["rejected_attacks"] == 1
    assert memory.defender_in_context == []
    assert "SYNTAX/TIMEOUT" in memory.attacker_in_context[-1]


def test_skipped_defender_suite_is_not_a_syntax_failure(tmp_path: Path) -> None:
    problem = load_problems(exam=False)[0]
    orch, *_ = _make(tmp_path, [problem.clean_code], problem)
    scoreboard = orch.run_self_play(num_turns=1, exam_interval=0, run_baseline_exam=False)

    suite = orch._turn_records[0]["verdict"]["defender_suite_result"]
    assert suite["syntax_valid"] is True
    assert suite["total_tests"] == len(problem.test_cases)  # never 0: safe to divide by
    assert suite["passed_count"] == suite["failed_count"] == 0
    assert suite["syntax_or_runtime_error"] is None

    # Defender metrics: defended-turn denominator, and None (not 0%) when nothing was defended
    metrics = scoreboard["self_play_metrics"]
    assert metrics["defended_turns"] == 0 and metrics["rejected_turns"] == 1
    assert metrics["defender_full_repair_rate_on_defended_pct"] is None
    assert metrics["defender_classification_accuracy_on_defended_pct"] is None
    assert scoreboard["llm_usage_metrics"]["defender_llm_rate_on_defended_pct"] is None
    # Deprecated keys stay present (None) so old scripts get no KeyError
    assert metrics["defender_full_repair_rate_pct"] is None
    assert metrics["defender_classification_accuracy_pct"] is None
    assert scoreboard["llm_usage_metrics"]["defender_llm_rate_pct"] is None


def test_cognee_backend_never_ingests_defender_lessons_for_rejected_turns(tmp_path: Path) -> None:
    problem = load_problems(exam=False)[0]
    referee = DeterministicReferee(min_broken_tests=1, max_broken_tests=2)
    valid = _valid_mutation(problem, referee)
    orch, _, _, memory, _ = _make(tmp_path, [problem.clean_code, valid], problem)

    ingested: list[tuple[str, str]] = []
    memory.active_backend = "cognee"
    memory.cognee_engine.add_lessons = lambda items: ingested.extend(items) or True  # type: ignore[method-assign]
    memory.flush_cognee = lambda: True  # type: ignore[method-assign]
    memory.cognee_engine.search_lessons = lambda *a, **k: []  # type: ignore[method-assign]

    orch.run_self_play(num_turns=2, exam_interval=0, run_baseline_exam=False)

    from ares.memory.cognee_engine import RealCogneeEngine

    datasets = [ds for ds, _ in ingested]
    # Turn 1 (rejected): attacker lesson only. Turn 2 (valid): attacker + defender.
    assert datasets.count(RealCogneeEngine.ATTACKER_DATASET) == 2
    assert datasets.count(RealCogneeEngine.DEFENDER_DATASET) == 1


def test_attacker_llm_failure_is_excluded_from_scoring_and_memory(tmp_path: Path) -> None:
    """HTTP / empty-JSON Attacker failures are infrastructure errors, not Attacker losses."""
    problem = load_problems(exam=False)[0]
    referee = DeterministicReferee(min_broken_tests=1, max_broken_tests=2)
    valid = _valid_mutation(problem, referee)
    orch, _, defender, memory, _ = _make(
        tmp_path, [problem.clean_code, valid], problem, llm_no_output=[True, False]
    )

    scoreboard = orch.run_self_play(num_turns=2, exam_interval=0, run_baseline_exam=False)

    failed = orch._turn_records[0]
    assert failed["verdict"]["attacker_llm_failed"] is True
    assert failed["verdict"]["defender_skipped"] is True
    assert failed["verdict"]["attacker_reward"] == 0.0
    assert failed["attacker_elo_after"] == 1200.0  # no ELO change
    assert failed["cognee_memory_ids"] == []  # nothing written to memory
    assert scoreboard["attacker_llm_failures"] == 1
    assert scoreboard["rejected_attacks"] == 0
    assert scoreboard["defended_turns"] == 1
    assert defender.calls == 1
    # Only the valid turn produced an episode / Attacker lesson
    assert len(memory.episodes) == 1
    assert len(memory.attacker_in_context) == 1
    assert (
        scoreboard["attacker_wins"] + scoreboard["defender_wins"] + scoreboard["draws"]
        + scoreboard["rejected_attacks"] + scoreboard["attacker_llm_failures"]
        == 2
    )


def test_attacker_retrieval_keeps_at_most_one_invalid_lesson(tmp_path: Path) -> None:
    problem = load_problems(exam=False)[0]
    memory = CogneeMemoryManager(store_dir=tmp_path / "mem", backend="local_graph", auto_export=False)
    for i in range(10):
        memory.episodes.append(
            {
                "episode_id": f"noop{i}",
                "problem_id": problem.problem_id,
                "function_name": problem.function_name,
                "ast_features": [],
                "attack_validity": "invalid_no_op_attack",
                "winner": "rejected",
                "injected_defect_type": "off_by_one_boundary",
                "attack_diff": "",
                "attacker_lesson": f"[FAILED ATTACK — NO-OP] lesson {i}",
            }
        )
    for i in range(3):
        memory.episodes.append(
            {
                "episode_id": f"valid{i}",
                "problem_id": "other",
                "function_name": "other",
                "ast_features": [],
                "attack_validity": "valid_subtle_attack",
                "winner": "defender",
                "injected_defect_type": "off_by_one_boundary",
                "attack_diff": "",
                "attacker_lesson": f"[CAUGHT SUBTLE ATTACK] lesson {i}",
            }
        )
    mems = memory.retrieve_attacker_memories(problem, top_k=4)
    assert sum("FAILED ATTACK" in m for m in mems) == 1
    assert sum("CAUGHT SUBTLE ATTACK" in m for m in mems) == 3


def test_legacy_episodes_without_attack_validity_are_backfilled(tmp_path: Path) -> None:
    src = CogneeMemoryManager(store_dir=tmp_path / "src", backend="local_graph", auto_export=False)
    src.episodes = [{"episode_id": "old1", "defender_lesson": "x"}]
    bundle = tmp_path / "b.json"
    src.export_portable_bundle(bundle)
    dst = CogneeMemoryManager(store_dir=tmp_path / "dst", backend="local_graph", auto_export=False)
    dst.import_portable_bundle(bundle, mode="replace")
    assert dst.episodes[0]["attack_validity"] == "unknown"
    import contextlib
    import sqlite3

    with contextlib.closing(sqlite3.connect(dst.sqlite_path)) as conn:
        row = conn.execute("SELECT attack_validity FROM episodes WHERE episode_id='old1'").fetchone()
    assert row == ("unknown",)


class _AlwaysDefectiveDefender(DefenderAgent):
    """Says 'defective' and rewrites every input into broken code."""

    def __init__(self) -> None:
        super().__init__(llm_client=LocalLLMClient(mode="adaptive_local"))

    def defend(self, problem, mutated_code, attacker_suite, memory, turn_id=1, memories=None):
        from ares.models import DefenderOutput

        return DefenderOutput(
            is_defective=True,
            predicted_defect_type="off_by_one_boundary",
            diagnosis="always defective",
            defense_strategy="rewrite",
            repaired_code=f"def {problem.function_name}(*args, **kwargs):\n    return None\n",
        )


def test_exam_clean_controls_catch_always_defective_defender(tmp_path: Path) -> None:
    from ares.agents.attacker import AttackerAgent
    from ares.evaluation.exam_evaluator import ExternalExamEvaluator

    exam = load_problems(exam=True)[:2]
    referee = DeterministicReferee(min_broken_tests=1, max_broken_tests=2)
    memory = CogneeMemoryManager(store_dir=tmp_path / "mem", backend="local_graph", auto_export=False)
    attacker = AttackerAgent(llm_client=LocalLLMClient(mode="adaptive_local"))
    evaluator = ExternalExamEvaluator(exam_problems=exam, referee=referee)

    honest = evaluator.run_exam(0, attacker, DefenderAgent(llm_client=LocalLLMClient(mode="adaptive_local")),
                                memory, 1200.0, 1200.0)
    assert honest.num_clean_controls == 2
    assert honest.defender_false_positive_rate == 0.0
    assert honest.defender_clean_control_pass_rate == 100.0

    bad = evaluator.run_exam(0, attacker, _AlwaysDefectiveDefender(), memory, 1200.0, 1200.0)
    assert bad.defender_bug_detection_rate == 100.0  # the old metric is fooled...
    assert bad.defender_false_positive_rate == 100.0  # ...the clean controls are not
    assert bad.defender_clean_control_pass_rate == 0.0

    off = ExternalExamEvaluator(exam_problems=exam, referee=referee, include_clean_controls=False)
    res = off.run_exam(0, attacker, _AlwaysDefectiveDefender(), memory, 1200.0, 1200.0)
    assert res.num_clean_controls == 0 and res.defender_false_positive_rate is None


def test_memory_learning_report_written_at_end_of_run(tmp_path: Path) -> None:
    import json

    problem = load_problems(exam=False)[0]
    referee = DeterministicReferee(min_broken_tests=1, max_broken_tests=2)
    valid = _valid_mutation(problem, referee)
    orch, *_ = _make(tmp_path, [problem.clean_code, valid], problem)
    orch.exam_problems = [problem]  # give the retrieval preview something to show
    scoreboard = orch.run_self_play(num_turns=2, exam_interval=0, run_baseline_exam=False)

    path = Path(scoreboard["memory_learning_report"]["path"])
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema"] == "ares-memory-learning-report-1.0"
    assert report["totals"]["episodes"] == 2
    assert report["attacker"]["episodes_by_outcome"]["no_op (all tests passed)"] == 1
    assert report["defender"]["usable_lesson_episodes"] == 1
    assert report["defender"]["excluded_episodes"] == {
        "defender_skipped (rejected by referee gate)": 1
    }
    preview = report["retrieval_preview"][0]
    assert preview["problem_id"] == problem.problem_id
    assert preview["defender_prompt_chars"] > 0
    # Scripted test Attacker has no prompts: the report skips its size instead of crashing
    assert "attacker_prompt_chars" not in preview and preview["attacker_memories"]
    assert isinstance(report["health"]["warnings"], list)


def test_cli_memory_report_never_modifies_source_store(tmp_path: Path) -> None:
    import hashlib
    import json

    from ares.cli import main

    problem = load_problems(exam=False)[0]
    referee = DeterministicReferee(min_broken_tests=1, max_broken_tests=2)
    valid = _valid_mutation(problem, referee)
    orch, _, _, memory, _ = _make(tmp_path, [problem.clean_code, valid], problem)
    orch.run_self_play(num_turns=2, exam_interval=0, run_baseline_exam=False)
    # Simulate a legacy clean lesson in the stored bundle
    bundle_path = Path(memory.bundle_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["defender_in_context"].append("[VERIFIED REPAIR PATTERN | AST: x | Defect: clean] legacy")
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    store = Path(memory.store_dir)
    before = {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in store.iterdir() if f.is_file()}
    out = tmp_path / "report.json"
    assert main(["--memory-report", str(store), "--memory-report-out", str(out), "--num-ctx", "4096"]) == 0
    after = {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in store.iterdir() if f.is_file()}
    assert before == after

    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["totals"]["episodes"] == 2
    assert report["defender"]["excluded_legacy_in_context_lessons"] == 1
    assert len(report["retrieval_preview"]) == len(load_problems(exam=True))
    assert report["health"]["num_ctx"] == 4096
