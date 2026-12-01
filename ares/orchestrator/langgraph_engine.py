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
from pathlib import Path
from typing import Any, Callable
import uuid
import time
from ares.orchestrator.checkpoint import TurnCheckpoint, fingerprint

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
        on_exam_complete: Callable[[ExamResult], None] | None = None,
        thread_id: str | None = None,
        initial_elo: float = 1200.0,
        bug_collector: GeneratedBugDatasetStore | None = None,
        checkpoint: TurnCheckpoint | None = None,
    ) -> None:
        self.problems = problems if problems is not None else load_problems(exam=False)
        self.exam_problems = exam_problems if exam_problems is not None else load_problems(exam=True)
        self.attacker = attacker or AttackerAgent()
        self.defender = defender or DefenderAgent()
        self.referee = referee or DeterministicReferee()
        self.memory = memory or CogneeMemoryManager()
        self.initial_elo = float(initial_elo)
        self.bug_collector = bug_collector
        self.checkpoint = checkpoint
        self.exam_evaluator = ExternalExamEvaluator(
            exam_problems=self.exam_problems, referee=self.referee
        )
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.on_turn_complete = on_turn_complete
        self.on_exam_complete = on_exam_complete
        self.thread_id = thread_id or f"ares-run-{uuid.uuid4().hex[:8]}"
        self.checkpointer = MemorySaver()
        self._turn_records: list[dict[str, Any]] = []
        self._exam_records: list[dict[str, Any]] = []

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
        self._turn_started = time.perf_counter()
        if self.checkpoint:
            self.checkpoint.begin(next_turn, problem.problem_id)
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
        if hasattr(self.attacker, "attack_candidates") and self.attacker.llm_client.mode != "adaptive_local":
            att_output, att_suite = self.attacker.attack_candidates(problem, self.memory, self.referee, att_memories,
                budget=getattr(self.attacker, "candidate_budget", 3),
                on_candidate=self.checkpoint.record_candidate if self.checkpoint else None)
        else:
            att_output = self.attacker.attack(problem, self.memory, turn_id=turn_id, memories=att_memories)
            att_suite = self.referee.execute_test_suite(att_output.mutated_code, problem.test_cases)
        return {
            "attacker_output": att_output.model_dump(),
            "attacker_suite_result": att_suite.model_dump(),
        }

    def _route_after_attack(self, state: ARESGraphState) -> str:
        """Referee gate: send the attack to the Defender only if it broke 1-2 tests."""
        att_suite = SuiteExecutionResult.model_validate(state["attacker_suite_result"])
        generation = state["attacker_output"].get("candidate_generation", {})
        if generation and not generation.get("accepted"):
            return "reject"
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
        # No clean reference patch or private Attacker candidate catalog is passed to Defender.
        defender_problem = (problem.model_copy(update={"clean_code": att_output.mutated_code, "candidate_mutations": []})
                            if att_output.candidate_generation else problem)
        def_suite = None
        if att_output.candidate_generation and hasattr(self.defender,"repair_candidates") and self.defender.llm_client.mode != "adaptive_local":
            def_output,def_suite=self.defender.repair_candidates(defender_problem,att_output.mutated_code,
                att_suite,self.referee,def_mem,budget=getattr(self.defender,"repair_budget",3),
                on_proposal=self.checkpoint.record_repair if self.checkpoint else None)
        else:
            def_output = self.defender.defend(problem=defender_problem,mutated_code=att_output.mutated_code,
                attacker_suite=None if self.defender.hide_test_results else att_suite,
                memory=self.memory,turn_id=turn_id,memories=def_mem)
        return {
            "defender_memories": def_mem,
            "defender_output": def_output.model_dump(),
            "defender_suite_result": def_suite.model_dump() if def_suite is not None else None,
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
            defender_suite=SuiteExecutionResult.model_validate(state["defender_suite_result"]) if state.get("defender_suite_result") else None,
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
        if att_output.candidate_generation and not verdict.defender_skipped:
            # Dynamic rule/Attacker labels are not independent diagnosis answers.
            # Defender lessons contain only its own diagnosis/edit and verified repair outcome.
            reflexion.defender_lesson = (
                f"[DEFENDER REPAIR EXPERIENCE] predicted={def_output.predicted_defect_type}; "
                f"repair_passed_all={verdict.defense_repaired_all_tests}. "
                f"Diagnosis: {def_output.diagnosis}\nOwn repair diff:\n{reflexion.repair_diff}"
            )
            if def_output.repair_protocol:
                reflexion.attacker_lesson = (f"[ATTACKER VALIDATED STRATEGY] {att_output.attack_strategy}; "
                    f"observed_failures={verdict.attacker_suite_result.failed_count}/5; outcome={verdict.winner}. "
                    f"Own mutation diff:\n{reflexion.attack_diff}")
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
        if att_output.candidate_generation:
            self.memory.record_candidate_feedback(problem, att_output.candidate_attempts, turn_id)
        if def_output.repair_protocol:
            review_view=problem.model_copy(update={"clean_code":att_output.mutated_code,"candidate_mutations":[]})
            self.memory.record_repair_feedback(review_view,def_output.repair_attempts,turn_id)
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
            runtime_seconds=time.perf_counter() - self._turn_started,
            attacker_retrieved_memory_ids=["lesson:" + fingerprint(text) for text in state.get("attacker_memories", [])],
            defender_retrieved_memory_ids=["lesson:" + fingerprint(text) for text in state.get("defender_memories", [])],
            repair_evaluation={
                "diagnosis_correct": None if verdict.defender_skipped else bool(def_output.is_defective),
                "diagnosis_score": None if verdict.defender_skipped else float(def_output.is_defective),
                "repair_score": None if verdict.defender_skipped else float(verdict.defense_repaired_all_tests),
                "preserved_original_passing_tests": None if verdict.defender_skipped else (
                    verdict.defender_suite_result.syntax_valid and not verdict.defender_suite_result.timed_out and
                    set(verdict.attacker_suite_result.passed_test_ids).issubset(verdict.defender_suite_result.passed_test_ids)),
                "classification_label_source": verdict.ground_truth_source,
            },
        )

        self._turn_records.append(record.model_dump())
        if self.checkpoint:
            committed = {key: state[key] for key in (
                "turn_id", "max_turns", "exam_interval", "attacker_elo", "defender_elo", "attacker_wins",
                "defender_wins", "draws", "rejected_attacks", "attacker_llm_failures")}
            self.checkpoint.commit(committed, self._turn_records, self.memory, len(self.problems))
        if self.on_turn_complete:
            self.on_turn_complete(record)

        # Store full turn logs outside LangGraph state to avoid O(N^2) MemorySaver snapshot bloat
        return {}

    def _node_periodic_external_exam(self, state: ARESGraphState) -> dict[str, Any]:
        # Flush any staged real Cognee lessons before running the external benchmark exam
        self.memory.flush_cognee()
        turn_id = state["turn_id"]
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
        return {}

    def _route_after_memory_update(self, state: ARESGraphState) -> str:
        turn_id = state.get("turn_id", 0)
        max_turns = state.get("max_turns", 25)
        exam_interval = state.get("exam_interval", 25)

        if exam_interval > 0 and (turn_id % exam_interval == 0 or turn_id == max_turns):
            return "run_exam"
        if turn_id < max_turns:
            return "next_turn"
        return "finish"

    def _route_after_exam(self, state: ARESGraphState) -> str:
        turn_id = state.get("turn_id", 0)
        max_turns = state.get("max_turns", 25)
        if turn_id < max_turns:
            return "next_turn"
        return "finish"

    def get_graph_checkpoint_state(self) -> Any:
        """Inspect the latest LangGraph MemorySaver checkpoint for this thread."""
        return self.graph.get_state({"configurable": {"thread_id": self.thread_id}})

    def run_self_play(self, num_turns=25, exam_interval=25, run_baseline_exam=True):
        if self.checkpoint:
            if self.memory.active_backend != "local_graph" or exam_interval != 0 or run_baseline_exam or self.bug_collector:
                raise ValueError("Checkpoint mode requires local_graph, no exams, and no bug collector")
            with self.checkpoint:
                return self._run_self_play(num_turns, exam_interval, run_baseline_exam)
        return self._run_self_play(num_turns, exam_interval, run_baseline_exam)

    def _run_self_play(
        self,
        num_turns: int = 25,
        exam_interval: int = 25,
        run_baseline_exam: bool = True,
    ) -> dict[str, Any]:
        """Execute the full LangGraph self-play loop and persist logs, exams, and scoreboard."""
        if num_turns < 0:
            raise ValueError(f"num_turns must be >= 0, got {num_turns}")
        if num_turns > 0 and not self.problems:
            raise ValueError("Cannot run self-play with an empty arena problem list.")

        self._turn_records = []
        self._exam_records = []

        if run_baseline_exam:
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

        if self.checkpoint:
            # Actual normalized problem data and controls are part of the identity too.
            self.checkpoint.identity = {**self.checkpoint.identity, "problems": fingerprint([p.model_dump() for p in self.problems]),
                                       "num_turns": num_turns, "exam_interval": exam_interval, "initial_elo": self.initial_elo}
            if hasattr(self.attacker, "attack_candidates") and self.attacker.llm_client.mode != "adaptive_local":
                client = self.attacker.llm_client
                self.checkpoint.identity["candidate_generation"] = {
                    "schema": "bounded-ast-v2-static-quality", "budget": self.attacker.candidate_budget,
                    "model": client.model_name, "temperature": client.temperature, "seed": client.seed}
                self.checkpoint.identity["repair_generation"]={"schema":"source-anchored-repair-v1",
                    "patch_mode":getattr(self.defender,"repair_patch_mode","auto"),
                    "budget":getattr(self.defender,"repair_budget",3)}
            saved = self.checkpoint.start(initial_state, self.memory)
            initial_state = saved["state"]
            self._turn_records = list(saved["completed_turns"])
            n = initial_state["turn_id"]
            if n != len(self._turn_records) or not 0 <= n <= num_turns:
                raise ValueError("Invalid checkpoint turn cursor")
            if saved["next_problem_index"] != n % len(self.problems):
                raise ValueError("Invalid checkpoint problem cursor")
            for i, record in enumerate(self._turn_records):
                if record["turn_id"] != i + 1 or record["problem_id"] != self.problems[i % len(self.problems)].problem_id:
                    raise ValueError("Invalid checkpoint record order")

        if num_turns > initial_state["turn_id"]:
            recursion_limit = max(500, num_turns * 14)
            final_state = self.graph.invoke(
                initial_state,
                config={
                    "configurable": {"thread_id": self.thread_id},
                    "recursion_limit": recursion_limit,
                },
            )
        else:
            final_state = initial_state
        self.memory.flush_cognee()

        summary = self._persist_outputs(final_state)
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
        }

        scoreboard = {
            "total_turns": total_turns,
            "attacker_wins": final_state.get("attacker_wins", 0),
            "defender_wins": final_state.get("defender_wins", 0),
            "draws": final_state.get("draws", 0),
            "rejected_attacks": final_state.get("rejected_attacks", rejected_turns),
            "attacker_llm_failures": final_state.get("attacker_llm_failures", llm_failure_turns),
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
            "adversarial_repair_metrics_v2": {
                "schema": "bounded-candidates-tasks-v1",
                "bounded_protocol_tasks": sum(bool(t["attacker_output"].get("candidate_generation")) for t in turns),
                "legacy_tasks_without_candidate_audit": sum(not bool(t["attacker_output"].get("candidate_generation")) for t in turns),
                "attacker_tasks_attempted": total_turns,
                "attack_candidates_evaluated": sum(a.get("docker_evaluated", False) for t in turns for a in t["attacker_output"].get("candidate_attempts", [])),
                "candidate_generation_attempts": sum(len(t["attacker_output"].get("candidate_attempts", [])) for t in turns),
                "attacker_tasks_exhausted": total_turns - n_defended,
                "accepted_self_play_rounds": n_defended,
                "successful_defender_repairs": full_repairs,
                "diagnosis_correct_rounds": sum(bool(t.get("repair_evaluation", {}).get("diagnosis_correct")) for t in defended_turns),
                "classification_matches_reference_label": correct_classifications,
                "classification_denominator": n_defended,
                "classification_note": "Dynamic labels may be mutation-rule/Attacker claims; match is not independent semantic ground truth.",
                "candidate_runtime_seconds": sum(a.get("runtime_seconds", 0) for t in turns for a in t["attacker_output"].get("candidate_attempts", [])),
                "legacy_turn_meaning": "Legacy turn counters count tasks, including rejected tasks, not accepted self-play rounds.",
                "task_budget": final_state.get("max_turns", total_turns),
                "interrupted_task_attempts": self.checkpoint.document.get("interrupted_attempts", []) if self.checkpoint else [],
            },
            "repair_feedback_metrics_v3": {
                "schema":"bounded-repair-v1", "accepted_rounds":n_defended,
                "feedback_protocol_rounds":sum(bool(t["defender_output"].get("repair_protocol")) for t in defended_turns),
                "repair_proposals":sum(len(t["defender_output"].get("repair_attempts",[])) for t in defended_turns),
                "first_attempt_repairs":sum(t["defender_output"].get("repair_protocol",{}).get("first_attempt_success",False) for t in defended_turns),
                "first_attempt_denominator":sum(bool(t["defender_output"].get("repair_protocol")) for t in defended_turns),
                "final_repairs":full_repairs,
                "initial_diagnosis_correct":sum(bool(t["defender_output"].get("repair_protocol",{}).get("initial_diagnosis",{}).get("is_defective")) for t in defended_turns),
                "final_diagnosis_correct":sum(bool(t.get("repair_evaluation",{}).get("diagnosis_correct")) for t in defended_turns),
                "classification_matches_reference_label":correct_classifications,
                "denominator":n_defended,
                "static_candidate_rejections":sum(sum(not c["eligible"] for c in t["attacker_output"].get("candidate_generation",{}).get("catalog_audit",[])) for t in turns),
            },
            "memory_system": memory_meta,
            "test_guided_repair_metrics_v4": {
                "schema": "source-anchored-repair-v1",
                "classification_protocol": "canonical-or-unknown-v1",
                "unknown_classifications": sum(t["defender_output"].get("predicted_defect_type") == "unknown" for t in defended_turns),
                "diagnosis_note": "Bug-presence recognition is separate from root-cause correctness; hypotheses are not independently labeled.",
                "static_repair_rejections": sum(sum(not p.get("docker_evaluated", False) for p in t["defender_output"].get("repair_attempts", [])) for t in defended_turns),
                "first_attempt_repairs": sum(t["defender_output"].get("repair_protocol", {}).get("first_attempt_success", False) for t in defended_turns),
                "final_repairs": full_repairs, "denominator": n_defended,
            },
            "cognee_portable_memory": memory_meta,
            "source_patch_metrics_v5": {
                "schema": "source-anchored-repair-v1",
                "valid_structured_patches": sum(sum(bool(p.get("structured_patch_valid")) for p in t["defender_output"].get("repair_attempts",[])) for t in defended_turns),
                "applied_patches": sum(sum(bool(p.get("patch_applied")) for p in t["defender_output"].get("repair_attempts",[])) for t in defended_turns),
                "docker_tested_proposals": sum(sum(bool(p.get("docker_evaluated")) for p in t["defender_output"].get("repair_attempts",[])) for t in defended_turns),
                "verified_successful_repairs": full_repairs, "accepted_rounds": n_defended,
            },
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
