"""Recovery tests use scripted outputs and in-memory test results; no artifact execution."""
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from ares.models import CodeProblem, UnitTestCase, AttackerOutput, DefenderOutput, SuiteExecutionResult
from ares.agents.llm_client import LocalLLMClient
from ares.memory.cognee_memory import CogneeMemoryManager
from ares.orchestrator.checkpoint import TurnCheckpoint, fingerprint
from ares.orchestrator.langgraph_engine import ARESLangGraphOrchestrator
from ares.referee.deterministic_referee import DeterministicReferee


class TrustedResults(DeterministicReferee):
    def execute_test_suite(self, code, tests):
        # Only a test double: never eval/exec, Docker, or host subprocess.
        broken = 1 if "return 0" in code else 0
        return SuiteExecutionResult(syntax_valid=True, total_tests=2, passed_count=2-broken,
                                    failed_count=broken, failed_test_ids=["T1"] if broken else [])


class Attacker:
    blind_mode = False
    hide_test_results = True
    llm_client = LocalLLMClient(mode="adaptive_local")

    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def attack(self, problem, memory, turn_id, memories=None):
        self.calls.append(turn_id)
        if turn_id == self.fail:
            # Represents a crash with dirty local state BEFORE commit.
            memory.attacker_strategy_stats["uncommitted"] = {"uses": 999}
            memory.export_portable_bundle()
            raise RuntimeError("interruption")
        return AttackerOutput(mutated_code="def f(): return 0", injected_defect_type="off_by_one_boundary",
                              targeted_edge_case="test", attack_strategy="test", expected_failing_tests=1,
                              explanation="test", used_llm=False)


class Defender:
    blind_mode = False
    hide_test_results = True
    llm_client = LocalLLMClient(mode="adaptive_local")

    def defend(self, problem, **kwargs):
        return DefenderOutput(is_defective=True, predicted_defect_type="off_by_one_boundary",
                              defect_location_line=1, diagnosis="test", defense_strategy="test",
                              repaired_code=problem.clean_code)


def make(root, resume=False, fail=None, callback=None, identity=None, count=3):
    problems = [CodeProblem(problem_id=f"P{i}", title="test", function_name="f", description="test",
                 mlcq_category="test", clean_code="def f(): return 1",
                 test_cases=[UnitTestCase(test_id=f"T{j}", description="test", call_expr="f()", expected_output=1)
                             for j in (1, 2)]) for i in range(count)]
    session = root / ("restored" if resume else "initial")
    memory = CogneeMemoryManager(store_dir=session, backend="local_graph")
    attacker = Attacker(fail)
    checkpoint = TurnCheckpoint(root / "checkpoint.json", identity or {"config": "same", "model": "same"}, resume)
    orch = ARESLangGraphOrchestrator(problems=problems, exam_problems=[], attacker=attacker,
             defender=Defender(), referee=TrustedResults(), memory=memory, output_dir=root / "outputs",
             checkpoint=checkpoint, on_turn_complete=callback)
    return orch, attacker, memory


def play(orch):
    return orch.run_self_play(num_turns=3, exam_interval=0, run_baseline_exam=False)


def test_checkpoint_resume_rolls_back_incomplete_memory_and_preserves_ratings(tmp_path):
    first, attacker, memory = make(tmp_path, fail=2)
    with pytest.raises(RuntimeError, match="interruption"):
        play(first)
    saved = json.loads((tmp_path / "checkpoint.json").read_text())
    assert saved["state"]["turn_id"] == 1
    assert saved["next_problem_index"] == 1
    assert saved["incomplete_turn"] == {"turn_id": 2, "problem_id": "P1"}
    assert len(saved["completed_turns"]) == len(saved["memory"]["episodes"]) == 1
    previous_rating = saved["state"]["defender_elo"]
    assert previous_rating > 1200
    assert "uncommitted" not in saved["memory"]["attacker_strategy_stats"]
    memory.close()
    resumed, attacker2, restored = make(tmp_path, resume=True)
    summary = play(resumed)
    assert attacker2.calls == [2, 3]
    assert "uncommitted" not in restored.attacker_strategy_stats
    assert len(restored.episodes) == 3
    with sqlite3.connect(restored.sqlite_path) as conn:
        assert conn.execute("select count(*) from episodes").fetchone()[0] == 3
    assert summary["defender_final_elo"] > previous_rating
    records = resumed._turn_records
    assert [t["turn_id"] for t in records] == [1, 2, 3]
    assert records[1]["attacker_retrieved_memory_ids"]
    assert records[1]["defender_retrieved_memory_ids"]
    assert all(t["runtime_seconds"] >= 0 for t in records)
    assert records[0]["attacker_retrieved_memory_ids"] == []
    assert summary["total_turns"] == summary["defender_wins"] == 3
    restored.close()


def test_crash_after_commit_and_completed_resume_do_not_replay(tmp_path):
    def interrupt(record):
        raise RuntimeError("after commit")
    first, _, mem = make(tmp_path, callback=interrupt)
    with pytest.raises(RuntimeError, match="after commit"):
        play(first)
    saved = json.loads((tmp_path / "checkpoint.json").read_text())
    assert saved["incomplete_turn"] is None and len(saved["completed_turns"]) == 1
    mem.close()
    resumed, attacker, mem = make(tmp_path, resume=True)
    play(resumed)
    assert attacker.calls == [2, 3]
    mem.close()
    # Simulate missing final report/output files: finished checkpoint rebuilds them without agents.
    again, attacker, mem = make(tmp_path, resume=True)
    summary = play(again)
    assert attacker.calls == [] and summary["total_turns"] == 3
    mem.close()


@pytest.mark.parametrize("change", ["config", "model", "manifest"])
def test_resume_rejects_identity_change(tmp_path, change):
    first, _, mem = make(tmp_path, fail=1)
    with pytest.raises(RuntimeError):
        play(first)
    mem.close()
    identity = {"config": "same", "model": "same", change: "different"}
    resumed, attacker, mem = make(tmp_path, resume=True, identity=identity)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        play(resumed)
    assert attacker.calls == [] and not mem.episodes
    mem.close()


def test_atomic_failure_preserves_previous_commit_and_lock(tmp_path, monkeypatch):
    import ares.orchestrator.checkpoint as module
    first, _, mem = make(tmp_path, fail=1)
    with pytest.raises(RuntimeError):
        play(first)
    before = (tmp_path / "checkpoint.json").read_bytes()
    def fail_replace(*args):
        raise OSError("disk failure")
    monkeypatch.setattr(module.os, "replace", fail_replace)
    with pytest.raises(OSError):
        module.atomic_json(tmp_path / "checkpoint.json", {"bad": True})
    assert (tmp_path / "checkpoint.json").read_bytes() == before
    with TurnCheckpoint(tmp_path / "checkpoint.json", {}):
        with pytest.raises(RuntimeError, match="locked"):
            with TurnCheckpoint(tmp_path / "checkpoint.json", {}):
                pass
    mem.close()


def test_report_uses_retrieval_and_runtime_without_prompts(tmp_path, monkeypatch):
    import experiments.quixbugs_10 as runner
    from ares.orchestrator.checkpoint import atomic_json
    root = tmp_path / "run"
    root.mkdir()
    orch, _, mem = make(root, count=10)
    orch.run_self_play(num_turns=10, exam_interval=0, run_baseline_exam=False)
    manifest = tmp_path / "manifest.json"
    atomic_json(manifest, {"problems": [{"problem_id": f"P{i}"} for i in range(10)]})
    monkeypatch.setattr(runner, "MANIFEST", manifest)
    atomic_json(root / "run_metadata.json", {"exit_code": 0})
    runner.report(root)
    runner.report(root)  # Derived reports can be safely rebuilt after interruption.
    report = json.loads((root / "experiment_report.json").read_text())
    assert len(report["rows"]) == 10
    assert report["rows"][1]["turn_runtime_seconds"] >= 0
    assert report["rows"][1]["attacker_retrieved_memory_ids"]
    assert "full_prompt" not in (root / "checkpoint.json").read_text()
    assert report["scoreboard"]["defender_wins"] == 10
    mem.close()


def test_hard_process_exit_releases_lock_and_preserves_commit(tmp_path):
    # A trusted child runs only these scripted doubles; no artifact is executed.
    script = (
        "import runpy,os; from pathlib import Path; "
        f"ns=runpy.run_path({str(Path(__file__).resolve())!r}); "
        f"orch,att,mem=ns['make'](Path({str(tmp_path)!r}), callback=lambda record: os._exit(17)); "
        "ns['play'](orch)"
    )
    child = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, timeout=20)
    assert child.returncode == 17, child.stderr.decode(errors="replace")
    resumed, attacker, memory = make(tmp_path, resume=True)
    result = play(resumed)
    assert attacker.calls == [2, 3] and result["total_turns"] == 3
    memory.close()


def test_selected_problem_hash_change_and_corruption_rejected(tmp_path):
    first, _, mem = make(tmp_path, fail=1)
    with pytest.raises(RuntimeError):
        play(first)
    mem.close()

    resumed, attacker, mem = make(tmp_path, resume=True)
    resumed.problems[0].clean_code = "def f(): return 99"
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        play(resumed)
    assert attacker.calls == []
    mem.close()
    path = tmp_path / "checkpoint.json"
    doc = json.loads(path.read_text())
    doc["state"]["attacker_elo"] = 99999
    path.write_text(json.dumps(doc))
    resumed, attacker, mem = make(tmp_path, resume=True)
    with pytest.raises(ValueError, match="checksum mismatch"):
        play(resumed)
    mem.close()


def test_memory_written_before_failed_commit_is_discarded(tmp_path, monkeypatch):
    first, _, memory = make(tmp_path)
    original = first.checkpoint.commit
    def fail_second(state, *args):
        if state["turn_id"] == 2:
            raise OSError("commit interrupted")
        original(state, *args)
    monkeypatch.setattr(first.checkpoint, "commit", fail_second)
    with pytest.raises(OSError, match="commit interrupted"):
        play(first)
    assert len(memory.episodes) == 2  # live store is ahead of the durable commit
    saved = json.loads((tmp_path / "checkpoint.json").read_text())
    assert len(saved["memory"]["episodes"]) == len(saved["completed_turns"]) == 1
    memory.close()
    resumed, attacker, memory = make(tmp_path, resume=True)
    play(resumed)
    assert attacker.calls == [2, 3]
    assert len(memory.episodes) == 3
    assert len({ep["episode_id"] for ep in memory.episodes}) == 3
    memory.close()
