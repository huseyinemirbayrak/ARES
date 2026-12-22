"""Real LangGraph StateGraph Orchestrator for ARES Adversarial Self-Play.

Uses genuine `langgraph.graph.StateGraph` + `MemorySaver` checkpointing to coordinate:
  select_problem_and_memory -> attacker_turn -> [referee gate]
      valid 1-2 test attack  -> defender_turn -> referee_evaluation
      invalid attack         -> referee_rejection (Defender never sees the code)
  -> generate_reflexion -> update_memory
  -> (periodic_external_exam | next_turn | END)
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from ares.agents.attacker import AttackerAgent
from ares.agents.defender import DefenderAgent
from ares.datasets.bug_collector import GeneratedBugDatasetStore
from ares.datasets.loader import load_problems
from ares.evaluation.exam_evaluator import (
    ExternalExamEvaluator,
    build_pre_post_comparison,
    render_pre_post_markdown,
)
from ares.memory.cognee_memory import CogneeMemoryManager
from ares.memory.learning_report import build_memory_learning_report
from ares.memory.reflexion import build_turn_reflexion
from ares.models import (
    ARESGraphState,
    AttackerOutput,
    CodeProblem,
    DefenderOutput,
    ExamResult,
    RefereeVerdict,
    SuiteExecutionResult,
    TurnRecord,
    TurnReflexion,
)
from ares.referee.deterministic_referee import DeterministicReferee


STANDARD_PROTOCOL_ID = "exam_t0_100_turns_exam_t100"
STANDARD_TURNS = 100
STANDARD_EXAM_INTERVAL = 100
STANDARD_EXAM_TURNS = (0, 100)


def _exam_turns(exams: list[dict[str, Any]]) -> list[int]:
    """Return sorted unique `after_turn` checkpoints from exam records."""
    turns: set[int] = set()
    for ex in exams:
        if isinstance(ex, dict) and "after_turn" in ex:
            try:
                turns.add(int(ex["after_turn"]))
            except (TypeError, ValueError):
                continue
    return sorted(turns)


def validate_standard_protocol(
    num_turns: int,
    exam_interval: int,
    run_baseline_exam: bool,
) -> None:
    """Enforce the mandatory protocol: T0 baseline exam -> 100 turns -> T100 final exam."""
    errors: list[str] = []
    if not run_baseline_exam:
        errors.append("run_baseline_exam must be True (T0 baseline exam cannot be disabled)")
    if num_turns != STANDARD_TURNS:
        errors.append(f"num_turns must be {STANDARD_TURNS}, got {num_turns}")
    if exam_interval != STANDARD_EXAM_INTERVAL:
        errors.append(
            f"exam_interval must be {STANDARD_EXAM_INTERVAL}, got {exam_interval}"
        )
    if errors:
        raise ValueError(
            f"Standard protocol ({STANDARD_PROTOCOL_ID}: T0 exam -> {STANDARD_TURNS} turns -> "
            f"T{STANDARD_TURNS} exam) violated: " + "; ".join(errors) + "."
        )


class ARESLangGraphOrchestrator:
    """Real LangGraph StateGraph + MemorySaver coordinator for ARES Self-Play."""

    def __init__(
        self,
        problems: list[CodeProblem] | None = None,
        exam_problems: list[CodeProblem] | None = None,
        attacker: AttackerAgent | None = None,
        defender: DefenderAgent | None = None,
        referee: DeterministicReferee | None = None,
        memory: CogneeMemoryManager | None = None,
        output_dir: str | Path = "outputs",
        on_turn_complete: Callable[[TurnRecord], None] | None = None,
        on_exam_start: Callable[[int, int], None] | None = None,
        on_exam_complete: Callable[[ExamResult], None] | None = None,
        thread_id: str | None = None,
        initial_elo: float = 1200.0,
        bug_collector: GeneratedBugDatasetStore | None = None,
        save_every: int = 1,
        final_exam_on_stop: bool = False,
    ) -> None:
        self.problems = problems if problems is not None else load_problems(exam=False)
        self.exam_problems = exam_problems if exam_problems is not None else load_problems(exam=True)
        self.attacker = attacker or AttackerAgent()
        self.defender = defender or DefenderAgent()
        self.referee = referee or DeterministicReferee()
        self.memory = memory or CogneeMemoryManager()
        self.initial_elo = float(initial_elo)
        self.bug_collector = bug_collector
        self.exam_evaluator = ExternalExamEvaluator(
            exam_problems=self.exam_problems, referee=self.referee
        )
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.on_turn_complete = on_turn_complete
        self.on_exam_start = on_exam_start
        self.on_exam_complete = on_exam_complete
        self.thread_id = thread_id or f"ares-run-{uuid.uuid4().hex[:8]}"
        self.checkpointer = MemorySaver()
        self._turn_records: list[dict[str, Any]] = []
        self._exam_records: list[dict[str, Any]] = []
        # Incremental saving / graceful stop
        self.save_every = max(1, int(save_every))
        self.final_exam_on_stop = bool(final_exam_on_stop)
        self._stop_event = threading.Event()
        self._stopped = False
        self._max_turns = 0
        self._exam_interval = STANDARD_EXAM_INTERVAL
        self._run_baseline_exam = True
        self._strict_protocol = False
        self._progress: dict[str, Any] = {}
        # Offset so llm_length_retr* counters cover the whole run (resumed runs included)
        self._length_retry_offset = (0, 0)

        self.graph = self._build_langgraph()

    def _build_langgraph(self):
        """Construct and compile the real LangGraph StateGraph workflow with MemorySaver."""
        workflow = StateGraph(ARESGraphState)

        workflow.add_node("select_problem_and_memory", self._node_select_problem_and_memory)
        workflow.add_node("attacker_turn", self._node_attacker_turn)
        workflow.add_node("defender_turn", self._node_defender_turn)
        workflow.add_node("referee_evaluation", self._node_referee_evaluation)
        workflow.add_node("referee_rejection", self._node_referee_rejection)
        workflow.add_node("generate_reflexion", self._node_generate_reflexion)
        workflow.add_node("update_memory", self._node_update_memory)
        workflow.add_node("periodic_external_exam", self._node_periodic_external_exam)

        workflow.add_edge(START, "select_problem_and_memory")
        workflow.add_edge("select_problem_and_memory", "attacker_turn")
        # Referee gate BEFORE the Defender: only valid 1-2 test attacks reach the Defender.
        workflow.add_conditional_edges(
            "attacker_turn",
            self._route_after_attack,
            {
                "defend": "defender_turn",
                "reject": "referee_rejection",
            },
        )
        workflow.add_edge("defender_turn", "referee_evaluation")
        workflow.add_edge("referee_evaluation", "generate_reflexion")
        workflow.add_edge("referee_rejection", "generate_reflexion")
        workflow.add_edge("generate_reflexion", "update_memory")

        workflow.add_conditional_edges(
            "update_memory",
            self._route_after_memory_update,
            {
                "run_exam": "periodic_external_exam",
                "next_turn": "select_problem_and_memory",
                "finish": END,
            },
        )

        workflow.add_conditional_edges(
            "periodic_external_exam",
            self._route_after_exam,
            {
                "next_turn": "select_problem_and_memory",
                "finish": END,
            },
        )

        return workflow.compile(checkpointer=self.checkpointer)

    def _node_select_problem_and_memory(
        self, state: ARESGraphState
    ) -> dict[str, Any]:
        next_turn = state.get("turn_id", 0) + 1
        problem = self.problems[(next_turn - 1) % len(self.problems)]
        att_mem = self.memory.retrieve_attacker_memories(problem)
        return {
            "turn_id": next_turn,
            "current_problem": problem.model_dump(),
            "attacker_memories": att_mem,
        }

    def _node_attacker_turn(self, state: ARESGraphState) -> dict[str, Any]:
        turn_id = state["turn_id"]
        problem = CodeProblem.model_validate(state["current_problem"])
        att_memories = state.get("attacker_memories", [])
        att_output = self.attacker.attack(
            problem, self.memory, turn_id=turn_id, memories=att_memories
        )
        att_suite = self.referee.execute_test_suite(
            att_output.mutated_code, problem.test_cases
        )
        return {
            "attacker_output": att_output.model_dump(),
            "attacker_suite_result": att_suite.model_dump(),
        }

    def _route_after_attack(self, state: ARESGraphState) -> str:
        """Referee gate: send the attack to the Defender only if it broke 1-2 tests."""
        att_suite = SuiteExecutionResult.model_validate(state["attacker_suite_result"])
        validity = self.referee.classify_attack_validity(att_suite)
        return "defend" if validity == "valid_subtle_attack" else "reject"

    def _node_referee_rejection(self, state: ARESGraphState) -> dict[str, Any]:
        """Score a rejected attack without ever running the Defender.

        The Attacker takes a one-sided ELO loss; the Defender's rating is unchanged.
        If the Attacker LLM produced no usable output (HTTP/transport error, empty JSON),
        the turn is an infrastructure failure: no reward, no ELO change, no memory lesson.
        """
        turn_id = state["turn_id"]
        problem = CodeProblem.model_validate(state["current_problem"])
        att_output = AttackerOutput.model_validate(state["attacker_output"])
        att_suite = SuiteExecutionResult.model_validate(state["attacker_suite_result"])
        llm_failed = bool(att_output.llm_no_output)
        verdict = self.referee.evaluate_rejected_attack(
            turn_id=turn_id,
            problem=problem,
            attacker_output=att_output,
            attacker_suite=att_suite,
            attacker_llm_failed=llm_failed,
        )
        skipped_defense = DefenderOutput(
            is_defective=False,
            predicted_defect_type="clean",
            defect_location_line=1,
            diagnosis="Defender skipped: attack rejected by the referee gate.",
            defense_strategy="SKIPPED (referee gate)",
            repaired_code="",
            used_llm=False,
            skipped=True,
        )
        cur_att_elo = state.get("attacker_elo", self.initial_elo)
        cur_def_elo = state.get("defender_elo", self.initial_elo)
        update: dict[str, Any] = {
            "verdict": verdict.model_dump(),
            "defender_memories": [],
            "defender_output": skipped_defense.model_dump(),
        }
        if llm_failed:
            update["attacker_elo"] = cur_att_elo
            update["defender_elo"] = cur_def_elo
            update["attacker_llm_failures"] = state.get("attacker_llm_failures", 0) + 1
        else:
            new_att_elo, new_def_elo = self.referee.penalize_rejected_attack_elo(
                cur_att_elo, cur_def_elo
            )
            update["attacker_elo"] = new_att_elo
            update["defender_elo"] = new_def_elo
            update["rejected_attacks"] = state.get("rejected_attacks", 0) + 1
        return update

    def _node_defender_turn(self, state: ARESGraphState) -> dict[str, Any]:
        turn_id = state["turn_id"]
        problem = CodeProblem.model_validate(state["current_problem"])
        att_output = AttackerOutput.model_validate(state["attacker_output"])
        att_suite = SuiteExecutionResult.model_validate(state["attacker_suite_result"])
        hide_results = self.defender.blind_mode or self.defender.hide_test_results
        failed_ids = [] if hide_results else att_suite.failed_test_ids
        def_mem = self.memory.retrieve_defender_memories(
            problem, att_output.mutated_code, failed_ids
        )
        def_output = self.defender.defend(
            problem=problem,
            mutated_code=att_output.mutated_code,
            attacker_suite=None if self.defender.hide_test_results else att_suite,
            memory=self.memory,
            turn_id=turn_id,
            memories=def_mem,
        )
        return {
            "defender_memories": def_mem,
            "defender_output": def_output.model_dump(),
        }

    def _node_referee_evaluation(self, state: ARESGraphState) -> dict[str, Any]:
        turn_id = state["turn_id"]
        problem = CodeProblem.model_validate(state["current_problem"])
        att_output = AttackerOutput.model_validate(state["attacker_output"])
        att_suite = SuiteExecutionResult.model_validate(state["attacker_suite_result"])
        def_output = DefenderOutput.model_validate(state["defender_output"])

        verdict = self.referee.evaluate_turn(
            turn_id=turn_id,
            problem=problem,
            attacker_output=att_output,
            defender_output=def_output,
            attacker_suite=att_suite,
        )
        new_att_elo, new_def_elo = self.referee.update_elo(
            state.get("attacker_elo", self.initial_elo),
            state.get("defender_elo", self.initial_elo),
            verdict.winner,
        )

        att_wins = state.get("attacker_wins", 0) + (1 if verdict.winner == "attacker" else 0)
        def_wins = state.get("defender_wins", 0) + (1 if verdict.winner == "defender" else 0)
        draws = state.get("draws", 0) + (1 if verdict.winner == "draw" else 0)

        return {
            "verdict": verdict.model_dump(),
            "attacker_elo": new_att_elo,
            "defender_elo": new_def_elo,
            "attacker_wins": att_wins,
            "defender_wins": def_wins,
            "draws": draws,
        }

    def _node_generate_reflexion(self, state: ARESGraphState) -> dict[str, Any]:
        """Dedicated LangGraph node synthesizing diff + AST Reflexion lessons for both agents."""
        turn_id = state["turn_id"]
        problem = CodeProblem.model_validate(state["current_problem"])
        att_output = AttackerOutput.model_validate(state["attacker_output"])
        def_output = DefenderOutput.model_validate(state["defender_output"])
        verdict = RefereeVerdict.model_validate(state["verdict"])

        hide_results = self.defender.hide_test_results or self.attacker.hide_test_results
        reflexion = build_turn_reflexion(
            turn_id=turn_id,
            problem=problem,
            attacker_output=att_output,
            defender_output=def_output,
            verdict=verdict,
            blind_attacker=self.attacker.blind_mode,
            blind_defender=self.defender.blind_mode,
            hide_test_results=hide_results,
        )
        return {"reflexion": reflexion.model_dump()}

    def _node_update_memory(self, state: ARESGraphState) -> dict[str, Any]:
        turn_id = state["turn_id"]
        problem = CodeProblem.model_validate(state["current_problem"])
        att_output = AttackerOutput.model_validate(state["attacker_output"])
        def_output = DefenderOutput.model_validate(state["defender_output"])
        verdict = RefereeVerdict.model_validate(state["verdict"])
        reflexion = (
            TurnReflexion.model_validate(state["reflexion"])
            if state.get("reflexion")
            else None
        )

        hide_results = self.defender.hide_test_results or self.attacker.hide_test_results
        # Infrastructure failures (Attacker LLM gave no usable output) teach nobody anything
        skip_learning = verdict.attacker_llm_failed
        mem_ids = [] if skip_learning else self.memory.record_turn_memory(
            turn_id=turn_id,
            problem=problem,
            attacker_output=att_output,
            defender_output=def_output,
            verdict=verdict,
            reflexion=reflexion,
            blind_attacker=self.attacker.blind_mode,
            blind_defender=self.defender.blind_mode,
            hide_test_results=hide_results,
        )

        if self.bug_collector is not None and not skip_learning:
            self.bug_collector.record_turn_bug(
                run_id=self.thread_id,
                turn_id=turn_id,
                problem=problem,
                attacker_output=att_output,
                defender_output=def_output,
                verdict=verdict,
                referee=self.referee,
                attacker_model=self.attacker.llm_client.model_name,
                defender_model=self.defender.llm_client.model_name,
            )

        record = TurnRecord(
            turn_id=turn_id,
            problem_id=problem.problem_id,
            problem_title=problem.title,
            mlcq_category=problem.mlcq_category,
            attacker_output=att_output,
            defender_output=def_output,
            verdict=verdict,
            attacker_elo_after=state["attacker_elo"],
            defender_elo_after=state["defender_elo"],
            cognee_memory_ids=mem_ids,
        )

        if self.on_turn_complete:
            self.on_turn_complete(record)

        # Store full turn logs outside LangGraph state to avoid O(N^2) MemorySaver snapshot bloat
        self._turn_records.append(record.model_dump())
        self._save_turn(self._turn_records[-1], state)
        return {}

    def _node_periodic_external_exam(self, state: ARESGraphState) -> dict[str, Any]:
        # Flush any staged real Cognee lessons before running the external benchmark exam
        self.memory.flush_cognee()
        turn_id = state["turn_id"]
        if self.on_exam_start:
            self.on_exam_start(turn_id, len(self.exam_problems))
        self._write_progress("running_exam")
        exam_res = self.exam_evaluator.run_exam(
            after_turn=turn_id,
            attacker=self.attacker,
            defender=self.defender,
            memory=self.memory,
            attacker_elo=state.get("attacker_elo", self.initial_elo),
            defender_elo=state.get("defender_elo", self.initial_elo),
        )
        if self.on_exam_complete:
            self.on_exam_complete(exam_res)

        self._exam_records.append(exam_res.model_dump())
        self._write_exams()
        self._write_progress("running")
        return {}

    def _route_after_memory_update(self, state: ARESGraphState) -> str:
        turn_id = state.get("turn_id", 0)
        max_turns = state.get("max_turns", 25)
        exam_interval = state.get("exam_interval", 25)

        # Graceful stop: only ever at a turn boundary, i.e. here
        if self._check_stop() and turn_id < max_turns:
            self._stopped = True
            return "run_exam" if self.final_exam_on_stop else "finish"

        if exam_interval > 0 and (turn_id % exam_interval == 0 or turn_id == max_turns):
            return "run_exam"
        if turn_id < max_turns:
            return "next_turn"
        return "finish"

    def _route_after_exam(self, state: ARESGraphState) -> str:
        turn_id = state.get("turn_id", 0)
        max_turns = state.get("max_turns", 25)
        if self._stopped:
            return "finish"
        if turn_id < max_turns:
            return "next_turn"
        return "finish"

    # ---- incremental saving / graceful stop / resume helpers ----

    def request_stop(self) -> None:
        """Ask the run to stop at the next turn boundary (signal-handler safe)."""
        self._stop_event.set()

    def _check_stop(self) -> bool:
        stop_file = self.output_dir / "STOP"
        if stop_file.exists():
            try:
                stop_file.unlink()
            except OSError:
                pass
            print("STOP file found, finishing after this turn and saving...")
            self._stop_event.set()
        return self._stop_event.is_set()

    def _llm_clients(self) -> list[Any]:
        """Distinct LLM clients of both agents (they may share one client)."""
        clients: dict[int, Any] = {}
        for agent in (self.attacker, self.defender):
            client = getattr(agent, "llm_client", None)
            if client is not None:
                clients[id(client)] = client
        return list(clients.values())

    def _client_length_retry_totals(self) -> tuple[int, int]:
        retries = successes = 0
        for client in self._llm_clients():
            r = getattr(client, "length_retries", 0)
            ok = getattr(client, "length_retry_successes", 0)
            retries += r if isinstance(r, int) else 0
            successes += ok if isinstance(ok, int) else 0
        return retries, successes

    def _llm_length_retry_counters(self) -> dict[str, int]:
        """Truncation resamples (done_reason=length) and how many produced parseable JSON."""
        retries, successes = self._client_length_retry_totals()
        return {
            "llm_length_retries": self._length_retry_offset[0] + retries,
            "llm_length_retry_successes": self._length_retry_offset[1] + successes,
        }

    def _reset_length_retry_offset(self, resume: bool) -> None:
        """Count from 0 for a new run; continue the previous progress.json totals on --resume."""
        prev_retries = prev_successes = 0
        path = self.output_dir / "progress.json"
        if resume and path.exists():
            try:
                prev = json.loads(path.read_text(encoding="utf-8"))
                prev_retries = int(prev.get("llm_length_retries", 0) or 0)
                prev_successes = int(prev.get("llm_length_retry_successes", 0) or 0)
            except (ValueError, AttributeError, TypeError):
                pass
        now_retries, now_successes = self._client_length_retry_totals()
        self._length_retry_offset = (prev_retries - now_retries, prev_successes - now_successes)

    def _protocol_fields(self) -> dict[str, Any]:
        completed = _exam_turns(self._exam_records)
        is_standard = self._strict_protocol or (
            self._max_turns == STANDARD_TURNS
            and self._exam_interval == STANDARD_EXAM_INTERVAL
            and self._run_baseline_exam
        )
        if is_standard:
            expected = list(STANDARD_EXAM_TURNS)
            complete = (
                not self._stopped
                and len(self._turn_records) == STANDARD_TURNS
                and completed == expected
            )
        else:
            expected_set: set[int] = {0} if self._run_baseline_exam else set()
            if self._exam_interval > 0 and self._max_turns > 0:
                expected_set.update(
                    range(self._exam_interval, self._max_turns + 1, self._exam_interval)
                )
                expected_set.add(self._max_turns)
            expected = sorted(expected_set)
            complete = (
                not self._stopped
                and len(self._turn_records) == self._max_turns
                and all(t in completed for t in expected)
            )
        return {
            "protocol": STANDARD_PROTOCOL_ID if is_standard else "custom",
            "expected_exam_turns": expected,
            "completed_exam_turns": completed,
            "exam_interval": self._exam_interval,
            "run_baseline_exam": self._run_baseline_exam,
            "protocol_complete": complete,
        }

    def _write_progress(self, status: str) -> None:
        self._progress.update(self._llm_length_retry_counters())
        self._progress.update(self._protocol_fields())
        self._progress["status"] = status
        self._progress["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._atomic_write_text(
            self.output_dir / "progress.json",
            json.dumps(self._progress, indent=2, ensure_ascii=False) + "\n",
        )

    def _write_exams(self) -> None:
        self._atomic_write_text(
            self.output_dir / "external_exams.json",
            json.dumps(self._exam_records, indent=2, ensure_ascii=False) + "\n",
        )

    def _save_turn(self, rec: dict[str, Any], state: ARESGraphState) -> None:
        """Append one turn to the JSONL log (fsync), refresh progress.json, persist memory."""
        turns_path = self.output_dir / "self_play_turns.jsonl"
        with turns_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._progress.update(
            {
                "turns_done": len(self._turn_records),
                "max_turns": self._max_turns,
                "attacker_wins": state.get("attacker_wins", 0),
                "defender_wins": state.get("defender_wins", 0),
                "rejected_attacks": state.get("rejected_attacks", 0),
                "attacker_llm_failures": state.get("attacker_llm_failures", 0),
                "attacker_elo": state.get("attacker_elo", self.initial_elo),
                "defender_elo": state.get("defender_elo", self.initial_elo),
                "last_problem_id": rec.get("problem_id"),
            }
        )
        self._write_progress("running")
        # record_turn_memory already writes SQLite and (auto_export) the portable bundle.
        # If auto_export is off, export the bundle every `save_every` turns.
        if not self.memory.auto_export and len(self._turn_records) % self.save_every == 0:
            self.memory.export_portable_bundle()

    def _load_previous_run(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        turns: list[dict[str, Any]] = []
        seen: set[int] = set()
        turns_path = self.output_dir / "self_play_turns.jsonl"
        if turns_path.exists():
            for line in turns_path.read_text(encoding="utf-8").splitlines():
                try:
                    t = json.loads(line)
                except ValueError:
                    continue  # truncated last line after a hard kill
                if isinstance(t, dict) and t.get("turn_id") not in seen:
                    seen.add(t.get("turn_id"))
                    turns.append(t)
        exams: list[dict[str, Any]] = []
        exams_path = self.output_dir / "external_exams.json"
        if exams_path.exists():
            try:
                exams = list(json.loads(exams_path.read_text(encoding="utf-8")))
            except ValueError:
                exams = []
        return turns, exams

    def _previous_progress(self) -> dict[str, Any]:
        """Read progress.json from an earlier run (empty dict if missing/corrupt)."""
        path = self.output_dir / "progress.json"
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _previous_memory_mode(self) -> str | None:
        """memory_mode recorded in an earlier progress.json (None for older runs without it)."""
        mode = self._previous_progress().get("memory_mode")
        return mode if mode in ("on", "off") else None

    @property
    def memory_mode(self) -> str:
        """'on' (normal learning) or 'off' (control run: no retrieval, no memory writes)."""
        return "on" if getattr(self.memory, "memory_enabled", True) else "off"

    def get_graph_checkpoint_state(self) -> Any:
        """Inspect the latest LangGraph MemorySaver checkpoint for this thread."""
        return self.graph.get_state({"configurable": {"thread_id": self.thread_id}})

    def run_self_play(
        self,
        num_turns: int = 25,
        exam_interval: int = 25,
        run_baseline_exam: bool = True,
        resume: bool = False,
        strict_protocol: bool = False,
    ) -> dict[str, Any]:
        """Execute the full LangGraph self-play loop and persist logs, exams, and scoreboard."""
        if strict_protocol:
            validate_standard_protocol(num_turns, exam_interval, run_baseline_exam)
        if num_turns < 0:
            raise ValueError(f"num_turns must be >= 0, got {num_turns}")
        if num_turns > 0 and not self.problems:
            raise ValueError("Cannot run self-play with an empty arena problem list.")

        self._stop_event.clear()
        self._stopped = False
        self._max_turns = num_turns
        self._exam_interval = int(exam_interval)
        self._run_baseline_exam = bool(run_baseline_exam)
        self._strict_protocol = bool(strict_protocol)
        stale_stop = self.output_dir / "STOP"
        if stale_stop.exists():
            stale_stop.unlink()
            print("Removed stale STOP file from the output directory.")

        initial_state: ARESGraphState = {
            "turn_id": 0,
            "max_turns": num_turns,
            "exam_interval": exam_interval,
            "attacker_elo": self.initial_elo,
            "defender_elo": self.initial_elo,
            "attacker_wins": 0,
            "defender_wins": 0,
            "draws": 0,
            "rejected_attacks": 0,
            "attacker_llm_failures": 0,
        }

        self._reset_length_retry_offset(resume)
        if resume:
            prev_prog = self._previous_progress()
            prev_mode = self._previous_memory_mode()
            if prev_mode is not None and prev_mode != self.memory_mode:
                raise ValueError(
                    f"Cannot resume: the run in {self.output_dir} used memory_mode={prev_mode!r}, "
                    f"but this run uses memory_mode={self.memory_mode!r}."
                )
            if strict_protocol:
                prev_max = prev_prog.get("max_turns")
                if prev_max is not None and int(prev_max) != STANDARD_TURNS:
                    raise ValueError(
                        f"Cannot resume under standard protocol ({STANDARD_PROTOCOL_ID}): "
                        f"previous run targeted max_turns={prev_max}, expected {STANDARD_TURNS}."
                    )
                prev_interval = prev_prog.get("exam_interval")
                if prev_interval is not None and int(prev_interval) != STANDARD_EXAM_INTERVAL:
                    raise ValueError(
                        f"Cannot resume under standard protocol ({STANDARD_PROTOCOL_ID}): "
                        f"previous run used exam_interval={prev_interval}, expected {STANDARD_EXAM_INTERVAL}."
                    )
                if prev_prog.get("protocol") == "custom":
                    raise ValueError(
                        f"Cannot resume under standard protocol ({STANDARD_PROTOCOL_ID}): "
                        f"previous run in {self.output_dir} used a custom protocol."
                    )
                exams_path = self.output_dir / "external_exams.json"
                if not exams_path.exists():
                    raise ValueError(
                        f"Cannot resume under standard protocol ({STANDARD_PROTOCOL_ID}): "
                        f"missing {exams_path} (baseline T0 exam is required)."
                    )
                try:
                    raw_exams = json.loads(exams_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise ValueError(
                        f"Cannot resume under standard protocol ({STANDARD_PROTOCOL_ID}): "
                        f"unreadable {exams_path}: {exc}"
                    ) from exc
                if not isinstance(raw_exams, list):
                    raise ValueError(
                        f"Cannot resume under standard protocol ({STANDARD_PROTOCOL_ID}): "
                        f"`{exams_path}` must contain a JSON list of exam records."
                    )
                exam_turns = _exam_turns(raw_exams)
                if 0 not in exam_turns:
                    raise ValueError(
                        f"Cannot resume under standard protocol ({STANDARD_PROTOCOL_ID}): "
                        f"baseline T0 exam (after_turn=0) not found in {exams_path}."
                    )
                unexpected_exams = [t for t in exam_turns if t not in STANDARD_EXAM_TURNS]
                if unexpected_exams:
                    raise ValueError(
                        f"Cannot resume under standard protocol ({STANDARD_PROTOCOL_ID}): "
                        f"unexpected exam turn(s) {unexpected_exams} in {exams_path}; "
                        f"expected only {list(STANDARD_EXAM_TURNS)}."
                    )
            self._turn_records, self._exam_records = self._load_previous_run()
            if not self._turn_records:
                raise ValueError(f"Nothing to resume: no turns found in {self.output_dir}")
            # Rewrite the log cleanly (drops a possibly truncated last line)
            self._atomic_write_text(
                self.output_dir / "self_play_turns.jsonl",
                "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in self._turn_records),
            )
            last = self._turn_records[-1]
            vs = [t["verdict"] for t in self._turn_records]
            initial_state.update(
                {
                    "turn_id": int(last["turn_id"]),
                    "attacker_elo": last["attacker_elo_after"],
                    "defender_elo": last["defender_elo_after"],
                    "attacker_wins": sum(1 for v in vs if v["winner"] == "attacker"),
                    "defender_wins": sum(1 for v in vs if v["winner"] == "defender"),
                    "draws": sum(1 for v in vs if v["winner"] == "draw"),
                    "attacker_llm_failures": sum(
                        1 for v in vs if v.get("attacker_llm_failed", False)
                    ),
                    "rejected_attacks": sum(
                        1
                        for v in vs
                        if v.get("defender_skipped", False)
                        and not v.get("attacker_llm_failed", False)
                    ),
                }
            )
            self._progress = {
                "memory_mode": self.memory_mode,
                "turns_done": len(self._turn_records),
                "max_turns": num_turns,
                "attacker_wins": initial_state["attacker_wins"],
                "defender_wins": initial_state["defender_wins"],
                "rejected_attacks": initial_state["rejected_attacks"],
                "attacker_llm_failures": initial_state["attacker_llm_failures"],
                "attacker_elo": initial_state["attacker_elo"],
                "defender_elo": initial_state["defender_elo"],
                "last_problem_id": (
                    self._turn_records[-1]["problem_id"] if self._turn_records else None
                ),
            }
            self._write_progress("running")
        else:
            self._turn_records = []
            self._exam_records = []
            (self.output_dir / "self_play_turns.jsonl").write_text("", encoding="utf-8")
            # Clear any stale external_exams.json before T0 runs so a crash never leaves old exams
            self._write_exams()
            if not self.memory.memory_enabled:
                # Control run: create the (empty) store bundle up front so reports find it
                self.memory.export_portable_bundle()
            self._progress = {
                "memory_mode": self.memory_mode,
                "turns_done": 0,
                "max_turns": num_turns,
                "attacker_wins": initial_state["attacker_wins"],
                "defender_wins": initial_state["defender_wins"],
                "rejected_attacks": initial_state["rejected_attacks"],
                "attacker_llm_failures": initial_state["attacker_llm_failures"],
                "attacker_elo": initial_state["attacker_elo"],
                "defender_elo": initial_state["defender_elo"],
                "last_problem_id": None,
            }
            self._write_progress("running_exam" if run_baseline_exam else "running")
            if run_baseline_exam:
                if self.on_exam_start:
                    self.on_exam_start(0, len(self.exam_problems))
                baseline_exam = self.exam_evaluator.run_exam(
                    after_turn=0,
                    attacker=self.attacker,
                    defender=self.defender,
                    memory=self.memory,
                    attacker_elo=self.initial_elo,
                    defender_elo=self.initial_elo,
                )
                if self.on_exam_complete:
                    self.on_exam_complete(baseline_exam)
                self._exam_records.append(baseline_exam.model_dump())
            self._write_exams()
            self._write_progress("running")

        try:
            if num_turns > initial_state["turn_id"]:
                recursion_limit = max(500, num_turns * 14)
                final_state = self.graph.invoke(
                    initial_state,
                    config={
                        "configurable": {"thread_id": self.thread_id},
                        "recursion_limit": recursion_limit,
                    },
                )
            elif (
                strict_protocol
                and initial_state["turn_id"] == STANDARD_TURNS
                and STANDARD_TURNS not in _exam_turns(self._exam_records)
            ):
                # Recover a run interrupted after turn 100 completed but before the T100 exam finished
                final_state = initial_state
                self._node_periodic_external_exam(final_state)
            else:
                final_state = initial_state
        except KeyboardInterrupt:
            self._write_progress("stopped")  # second Ctrl+C: keep what is already saved
            raise
        self.memory.flush_cognee()

        summary = self._persist_outputs(final_state)
        self._write_progress("stopped" if self._stopped else "finished")
        return summary

    @staticmethod
    def _atomic_write_text(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)

    def _persist_outputs(self, final_state: ARESGraphState) -> dict[str, Any]:
        """Write JSONL turn logs, external exam comparisons, and honest scoreboard summary."""
        turns = list(self._turn_records)
        exams = list(self._exam_records)

        turns_path = self.output_dir / "self_play_turns.jsonl"
        self._atomic_write_text(
            turns_path,
            "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in turns),
        )

        exams_path = self.output_dir / "external_exams.json"
        self._atomic_write_text(
            exams_path,
            json.dumps(exams, indent=2, ensure_ascii=False) + "\n",
        )

        total_turns = len(turns)
        valid_attacks = sum(
            1
            for t in turns
            if t["verdict"]["attack_validity"] == "valid_subtle_attack"
        )
        # Defender metrics only count turns the Defender actually played (valid attacks)
        defended_turns = [t for t in turns if not t["verdict"].get("defender_skipped", False)]
        llm_failure_turns = sum(1 for t in turns if t["verdict"].get("attacker_llm_failed", False))
        rejected_turns = total_turns - len(defended_turns) - llm_failure_turns
        n_defended = len(defended_turns)

        def _pct(num: int, den: int) -> float | None:
            """Percentage, or None when there is no data (den == 0) instead of a misleading 0%."""
            return round((num / den) * 100.0, 2) if den > 0 else None

        full_repairs = sum(
            1 for t in defended_turns if t["verdict"]["defense_repaired_all_tests"]
        )
        correct_classifications = sum(
            1 for t in defended_turns if t["verdict"]["classification_correct"]
        )
        attacker_llm_turns = sum(1 for t in turns if t["attacker_output"].get("used_llm"))
        defender_llm_turns = sum(1 for t in defended_turns if t["defender_output"].get("used_llm"))

        exam_improvement: dict[str, Any] = {}
        pre_post_comparison: dict[str, Any] = {}
        pre_post_report_paths: dict[str, str] = {}
        if len(exams) >= 2:
            first_ex = exams[0]
            last_ex = exams[-1]
            exam_improvement = {
                "baseline_turn": first_ex["after_turn"],
                "final_turn": last_ex["after_turn"],
                "attacker_valid_subtle_rate_delta": round(
                    last_ex["attacker_valid_subtle_rate"]
                    - first_ex["attacker_valid_subtle_rate"],
                    2,
                ),
                "defender_full_repair_rate_delta": round(
                    last_ex["defender_full_repair_rate"]
                    - first_ex["defender_full_repair_rate"],
                    2,
                ),
                "defender_bug_detection_rate_delta": round(
                    last_ex.get("defender_bug_detection_rate", 0.0)
                    - first_ex.get("defender_bug_detection_rate", 0.0),
                    2,
                ),
                "defender_avg_test_pass_rate_delta": round(
                    last_ex.get("defender_avg_test_pass_rate", 0.0)
                    - first_ex.get("defender_avg_test_pass_rate", 0.0),
                    2,
                ),
                "defender_classification_accuracy_delta": round(
                    last_ex["defender_classification_accuracy"]
                    - first_ex["defender_classification_accuracy"],
                    2,
                ),
                "defender_combined_score_delta": round(
                    last_ex["defender_combined_score"]
                    - first_ex["defender_combined_score"],
                    2,
                ),
                "cognee_knowledge_nodes_added": (
                    last_ex["cognee_knowledge_nodes"]
                    - first_ex["cognee_knowledge_nodes"]
                ),
            }
            for ctrl_key in ("defender_clean_control_pass_rate", "defender_false_positive_rate"):
                b_val = first_ex.get(ctrl_key)
                a_val = last_ex.get(ctrl_key)
                exam_improvement[f"{ctrl_key}_delta"] = (
                    round(a_val - b_val, 2) if a_val is not None and b_val is not None else None
                )
            pre_post_comparison = build_pre_post_comparison(first_ex, last_ex)
            pre_post_json_path = self.output_dir / "pre_post_comparison.json"
            pre_post_md_path = self.output_dir / "pre_post_comparison.md"
            self._atomic_write_text(
                pre_post_json_path,
                json.dumps(pre_post_comparison, indent=2, ensure_ascii=False) + "\n",
            )
            self._atomic_write_text(
                pre_post_md_path,
                render_pre_post_markdown(pre_post_comparison),
            )
            pre_post_report_paths = {
                "json": str(pre_post_json_path),
                "markdown": str(pre_post_md_path),
            }
        elif self._stopped:
            pre_post_note = (
                "No later exam exists (run stopped early before another exam completed); "
                "only the baseline exam is available, so no pre/post comparison was computed."
            )
            self._atomic_write_text(
                self.output_dir / "pre_post_comparison.json",
                json.dumps({"note": pre_post_note}, indent=2) + "\n",
            )
            exam_improvement = {}
            pre_post_report_paths = {"note": pre_post_note}
            md_stale = self.output_dir / "pre_post_comparison.md"
            if md_stale.exists():
                md_stale.unlink()
        else:
            # Remove stale pre/post files from earlier multi-exam runs in the same output_dir
            for stale_name in ("pre_post_comparison.json", "pre_post_comparison.md"):
                stale_path = self.output_dir / stale_name
                if stale_path.exists():
                    stale_path.unlink()

        generated_bug_summary = (
            self.bug_collector.flush() if self.bug_collector is not None else {}
        )

        # Human-readable JSON of what each agent has learned (+ what it would retrieve now)
        learning_report_path = self.output_dir / "memory_learning_report.json"
        try:
            learning_report = build_memory_learning_report(
                self.memory,
                preview_problems=self.exam_problems,
                attacker=self.attacker,
                defender=self.defender,
                num_ctx=getattr(getattr(self.defender, "llm_client", None), "num_ctx", None),
            )
            self._atomic_write_text(
                learning_report_path,
                json.dumps(learning_report, indent=2, ensure_ascii=False) + "\n",
            )
            learning_report_info: dict[str, Any] = {
                "path": str(learning_report_path),
                "warnings": learning_report["health"]["warnings"],
            }
        except Exception as exc:  # never lose a finished run because the report failed
            learning_report_info = {"path": None, "error": f"{type(exc).__name__}: {exc}"}

        memory_meta = {
            "active_backend": self.memory.active_backend,
            "backend_status_reason": self.memory.backend_status_reason,
            "cognee_ingested_turns": self.memory.cognee_ingested_count,
            "cognee_search_calls": self.memory.cognee_search_count,
            "cognee_errors": list(self.memory.cognee_engine.errors[-10:]),
            "bundle_path": str(self.memory.bundle_path),
            "sqlite_path": str(self.memory.sqlite_path),
            "total_nodes": len(self.memory.nodes),
            "total_edges": len(self.memory.edges),
            "total_episodes": len(self.memory.episodes),
            "memory_mode": self.memory_mode,
        }

        try:
            self.memory.export_portable_bundle()
        except Exception:  # never lose a finished run because the bundle export failed
            pass

        scoreboard = {
            **self._protocol_fields(),
            "memory_mode": self.memory_mode,
            "stopped_early": self._stopped,
            "turns_requested": self._max_turns,
            "total_turns": total_turns,
            "attacker_wins": final_state.get("attacker_wins", 0),
            "defender_wins": final_state.get("defender_wins", 0),
            "draws": final_state.get("draws", 0),
            "rejected_attacks": final_state.get("rejected_attacks", rejected_turns),
            "attacker_llm_failures": final_state.get("attacker_llm_failures", llm_failure_turns),
            **self._llm_length_retry_counters(),
            "defended_turns": n_defended,
            "attacker_final_elo": final_state.get("attacker_elo", self.initial_elo),
            "defender_final_elo": final_state.get("defender_elo", self.initial_elo),
            "langgraph_orchestrator": {
                "framework": "langgraph.StateGraph",
                "checkpointer": "MemorySaver",
                "thread_id": self.thread_id,
                "nodes": [
                    "select_problem_and_memory",
                    "attacker_turn",
                    "defender_turn",
                    "referee_evaluation",
                    "referee_rejection",
                    "generate_reflexion",
                    "update_memory",
                    "periodic_external_exam",
                ],
            },
            "llm_usage_metrics": {
                "attacker_llm_turns": attacker_llm_turns,
                "defender_llm_turns": defender_llm_turns,
                "attacker_llm_rate_pct": round(
                    (attacker_llm_turns / max(1, total_turns)) * 100.0, 2
                ),
                "attacker_llm_failure_turns": llm_failure_turns,
                # Renamed from `defender_llm_rate_pct`: denominator is defended turns only
                "defender_llm_rate_on_defended_pct": _pct(defender_llm_turns, n_defended),
                # Deprecated pre-gate key, kept as None so old scripts get no KeyError
                "defender_llm_rate_pct": None,
            },
            "self_play_metrics": {
                "metrics_schema": "referee-gate-v1",
                "total_turns": total_turns,
                "defended_turns": n_defended,
                "rejected_turns": rejected_turns,
                "attacker_llm_failure_turns": llm_failure_turns,
                "valid_subtle_attack_rate_pct": round(
                    (valid_attacks / max(1, total_turns)) * 100.0, 2
                ),
                "rejected_attack_rate_pct": round(
                    (rejected_turns / max(1, total_turns)) * 100.0, 2
                ),
                # Renamed from `defender_full_repair_rate_pct` / `defender_classification_accuracy_pct`
                # (pre-gate keys divided by ALL turns, including clean no-op turns). These divide by
                # defended turns (valid attacks that reached the Defender) and are NOT comparable
                # with pre-gate reports.
                # None (not 0%) when the Defender played no turns
                "defender_full_repair_rate_on_defended_pct": _pct(full_repairs, n_defended),
                "defender_classification_accuracy_on_defended_pct": _pct(
                    correct_classifications, n_defended
                ),
                # Deprecated pre-gate keys, kept as None so old scripts get no KeyError
                "defender_full_repair_rate_pct": None,
                "defender_classification_accuracy_pct": None,
                "deprecated_keys": [
                    "self_play_metrics.defender_full_repair_rate_pct",
                    "self_play_metrics.defender_classification_accuracy_pct",
                    "llm_usage_metrics.defender_llm_rate_pct",
                ],
            },
            "memory_system": memory_meta,
            "cognee_portable_memory": memory_meta,
            "external_exam_improvement": exam_improvement,
            "pre_post_comparison": pre_post_comparison,
            "pre_post_report_paths": pre_post_report_paths,
            "generated_bug_dataset": generated_bug_summary,
            "memory_learning_report": learning_report_info,
            "external_exams": exams,
        }

        scoreboard_path = self.output_dir / "scoreboard_summary.json"
        self._atomic_write_text(
            scoreboard_path,
            json.dumps(scoreboard, indent=2, ensure_ascii=False) + "\n",
        )
        return scoreboard
