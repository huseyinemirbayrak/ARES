"""Check/report the main ARES experiment; execute only with --run or --resume."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import contextlib
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / "configs/quixbugs_10_3b.yaml"
MANIFEST = ROOT / "experiments/quixbugs_10_manifest.json"
VALIDATION = ROOT / "experiments/quixbugs_10_validation.json"


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def check():
    from ares.cli import build_parser, load_game_config
    from ares.datasets.external_suites import load_quixbugs_suite

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    available = {p.problem_id: p for p in load_quixbugs_suite()}  # File parsing only.
    problems = [available[p["problem_id"]] for p in manifest["problems"]]
    assert problems and len({p.problem_id for p in problems}) == len(problems)
    assert len({p.function_name for p in problems}) == len(problems)
    for problem, expected in zip(problems, manifest["problems"]):
        assert problem.problem_id == expected["problem_id"]
        assert hashlib.sha256(problem.model_dump_json().encode()).hexdigest() == expected["sha256"]
        assert len(problem.test_cases) == 5
    cfg = load_game_config(CONFIG)
    args = build_parser(cfg).parse_args([])
    assert (args.turns, args.exam_interval, args.num_ctx, args.llm_mode) == (len(problems), 0, 4096, "ollama")
    assert not cfg["self_play"]["run_baseline_exam"]
    assert args.strict_llm and args.memory_backend == "local_graph" and not args.save_generated_bugs
    assert args.attacker_model == args.defender_model == manifest["model"]
    assert args.base_url == "http://localhost:11434"
    assert Path(cfg["datasets"]["external_exam_dataset_path"]).read_text(encoding="utf-8").strip() == "[]"
    return manifest, problems


def docker_ready():
    def output(arguments):
        try:
            result = subprocess.run(["docker", *arguments], capture_output=True,
                                    text=True, encoding="utf-8", errors="replace", timeout=15, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Docker preflight could not complete: {exc}") from exc
        # Some Docker versions return zero for formatted info even when daemon
        # access fails. Empty stdout plus an error on stderr is not readiness.
        if result.returncode != 0 or result.stderr.strip() or not result.stdout.strip():
            raise RuntimeError(
                f"Docker preflight failed ({' '.join(arguments)}): return code={result.returncode}, "
                f"stdout={result.stdout[:1000]!r}, stderr={result.stderr[:1000]!r}. "
                "Check Docker daemon access from this execution context; no experiment was started."
            )
        return result.stdout.strip()

    os_type = output(["info", "--format", "{{.OSType}}"])
    if os_type != "linux":
        raise RuntimeError(f"Docker preflight requires Linux containers; received OSType={os_type!r}")
    image = output(["image", "inspect", "python:3.11-slim", "--format", "{{.Id}}"])
    if not image.startswith("sha256:") or len(image) != 71 or any(c not in "0123456789abcdef" for c in image[7:]):
        raise RuntimeError(f"Docker preflight returned an invalid image ID: {image!r}")
    return image


def verify(manifest, problems):
    from ares.referee.deterministic_referee import DeterministicReferee

    if VALIDATION.exists():
        raise FileExistsError("Reference verification already exists; refusing to overwrite")
    image = docker_ready()
    referee = DeterministicReferee(execution_backend="docker")
    results = []
    for problem in problems:
        started = time.perf_counter()
        suite = referee.execute_test_suite(problem.clean_code, problem.test_cases)
        assert suite.syntax_valid and not suite.timed_out and suite.passed_count == 5, suite.model_dump()
        results.append({"problem_id": problem.problem_id, "function_name": problem.function_name,
                        "reference_seconds": time.perf_counter() - started, "suite": suite.model_dump()})
        print(problem.problem_id, problem.function_name, "5/5 reference tests passed in Docker", flush=True)
    write_new(VALIDATION, {"manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                           "docker_image": image, "results": results})


def report(directory):
    directory = Path(directory).resolve()
    turns = [json.loads(line) for line in (directory / "outputs/self_play_turns.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected_ids = [p["problem_id"] for p in manifest["problems"]]
    assert [t["problem_id"] for t in turns] == expected_ids, "Incomplete, reordered, or repeated turns"
    assert [t["turn_id"] for t in turns] == list(range(1, len(expected_ids) + 1))
    rows = []
    for turn in turns:
        verdict = turn["verdict"]
        defended = not verdict["defender_skipped"]
        rows.append({"turn": turn["turn_id"], "problem_id": turn["problem_id"],
                     "attack_validity": verdict["attack_validity"],
                     "attacker_llm_failed": verdict.get("attacker_llm_failed", False),
                     "broken_tests": verdict["attacker_suite_result"]["failed_count"],
                     "defender_played": defended,
                     "repair_success": verdict["defense_repaired_all_tests"] if defended else None,
                     "classification_correct": verdict["classification_correct"] if defended else None,
                     "label_source": verdict.get("ground_truth_source"), "winner": verdict["winner"],
                     "attacker_reward": verdict["attacker_reward"], "defender_reward": verdict["defender_reward"],
                     "memory_ids_written": turn.get("cognee_memory_ids", []),
                     "turn_runtime_seconds": turn.get("runtime_seconds"),
                     "attacker_retrieved_memory_ids": turn.get("attacker_retrieved_memory_ids", []),
                     "defender_retrieved_memory_ids": turn.get("defender_retrieved_memory_ids", [])})
        rows[-1].update(candidate_attempts=len(turn["attacker_output"].get("candidate_attempts", [])),
                        diagnosis_correct=turn.get("repair_evaluation", {}).get("diagnosis_correct"),
                        repair_score=turn.get("repair_evaluation", {}).get("repair_score"),
                        preserved_original_passing_tests=turn.get("repair_evaluation", {}).get("preserved_original_passing_tests"))
        rows[-1].update(repair_proposals=len(turn["defender_output"].get("repair_attempts",[])),
            repair_patch_mode=turn["defender_output"].get("repair_protocol",{}).get("requested_patch_mode"),
            valid_structured_patches=sum(bool(p.get("structured_patch_valid")) for p in turn["defender_output"].get("repair_attempts",[])),
            applied_patches=sum(bool(p.get("patch_applied")) for p in turn["defender_output"].get("repair_attempts",[])),
            docker_tested_repairs=sum(bool(p.get("docker_evaluated")) for p in turn["defender_output"].get("repair_attempts",[])),
            raw_predicted_defect_type=turn["defender_output"].get("raw_predicted_defect_type"),
            predicted_defect_type=turn["defender_output"].get("predicted_defect_type"),
            classification_protocol=turn["defender_output"].get("classification_protocol"),
            first_attempt_repair=turn["defender_output"].get("repair_protocol",{}).get("first_attempt_success"),
            final_repair=turn["defender_output"].get("repair_protocol",{}).get("final_success"))
    # Derived files can be rebuilt from the authoritative checkpoint after a crash.
    from ares.orchestrator.checkpoint import atomic_json
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    temporary = directory / "experiment_report.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as output:
        output.write(stream.getvalue())
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, directory / "experiment_report.csv")
    atomic_json(directory / "experiment_report.json", {
        "rows": rows, "run": json.loads((directory / "run_metadata.json").read_text(encoding="utf-8")),
        "limitations": ["Lesson IDs are hashes of actual retrieved strings, distinct from memory IDs written.",
                        "Runtime excludes downtime and earlier abandoned attempts; no full prompts are logged.",
                        "Repair/classification denominators include only turns where Defender played. Labels may originate from attacker_claim."],
        "scoreboard": json.loads((directory / "outputs/scoreboard_summary.json").read_text(encoding="utf-8"))})


def run(manifest, resume=None):
    import httpx
    import yaml
    from ares.agents.llm_client import LocalLLMClient
    from ares.agents.attacker import AttackerAgent
    from ares.agents.defender import DefenderAgent
    from ares.memory.cognee_memory import CogneeMemoryManager
    from ares.referee.deterministic_referee import DeterministicReferee
    from ares.orchestrator.langgraph_engine import ARESLangGraphOrchestrator
    from ares.orchestrator.checkpoint import TurnCheckpoint, atomic_json

    validation = json.loads(VALIDATION.read_text(encoding="utf-8"))
    if validation["manifest_sha256"] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest():
        raise ValueError("Reference validation manifest mismatch")
    image = docker_ready()
    if image != validation["docker_image"]:
        raise ValueError("Image changed since reference verification")

    class ExactOllamaClient(LocalLLMClient):
        def is_live_llm_available(self):
            models = httpx.get(self.base_url + "/api/tags", timeout=5).json()["models"]
            if not any(m["name"] == self.model_name and m["digest"].removeprefix("sha256:") == manifest["model_digest"] for m in models):
                raise RuntimeError("Exact Ollama model/digest unavailable; substitution forbidden")
            return True

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    _, problems = check()
    identity = {
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        # Retain effective scientific settings, never arbitrary config/API-key fields.
        "configuration": {
            "candidate_budget": cfg["self_play"].get("attacker_candidates", 3),
            "generation_seed": cfg["llm"].get("seed"),
            "candidate_protocol": "bounded-ast-v2-static-quality",
            "repair_protocol":"source-anchored-repair-v1", "classification_protocol":"canonical-or-unknown-v1",
            "repair_patch_mode":cfg["self_play"].get("defender_patch_mode","auto"),
            "repair_budget":cfg["self_play"].get("defender_repairs",3),
            "self_play": {key: cfg["self_play"].get(key) for key in (
                "default_turns", "exam_interval", "run_baseline_exam", "strict_llm", "hide_test_results",
                "blind_attacker", "blind_defender", "in_context_history_window", "elo_initial_rating", "elo_k_factor")},
            "referee": {key: cfg["referee"].get(key) for key in (
                "min_broken_tests_for_valid_attack", "max_broken_tests_for_valid_attack", "execution_timeout_seconds", "rewards")},
            "memory": {key: cfg["memory"].get(key) for key in ("backend", "top_k_memories", "auto_export_portable_snapshot")},
            "llm": {key: cfg["llm"].get(key) for key in ("mode", "num_ctx", "timeout_seconds")},
            "temperatures": {role: cfg["llm"][role + "_model"]["temperature"] for role in ("attacker", "defender")},
        },
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "model": manifest["model"], "model_digest": manifest["model_digest"], "docker_image": image,
        "implementation": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (list((ROOT / "ares").glob("*.py")) +
                                     [p for folder in ("agents", "referee", "orchestrator", "memory", "evaluation")
                                      for p in (ROOT / "ares" / folder).glob("*.py")] +
                                     list((ROOT / "configs/prompts").glob("*.yaml")) + [Path(__file__)])},
    }
    if resume:
        directory = Path(resume).resolve()
        if not directory.is_relative_to((ROOT / "experiment_runs").resolve()):
            raise ValueError("Resume directory must be under experiment_runs")
        if not (directory / "checkpoint.json").is_file():
            raise FileNotFoundError("No durable checkpoint in resume directory")
    else:
        directory = ROOT / "experiment_runs" / (f"quixbugs{len(problems)}_3b_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
        directory.mkdir(parents=True, exist_ok=False)
    # New session directory avoids loading corrupt/partially written live memory.
    # The committed snapshot is restored before the first graph node runs.
    checkpoint = TurnCheckpoint(directory / "checkpoint.json", identity, resume=bool(resume))
    memory = CogneeMemoryManager(store_dir=directory / "memory" / ("session_" + uuid.uuid4().hex),
        backend="local_graph", in_context_window=cfg["self_play"].get("in_context_history_window", 6),
        top_k_memories=cfg["memory"].get("top_k_memories", 4), auto_export=True)
    clients = {}
    for role in ("attacker", "defender"):
        model = cfg["llm"][role + "_model"]
        clients[role] = ExactOllamaClient(provider="ollama", model_name=model["model_name"],
            base_url=model["base_url"], temperature=model["temperature"], mode="ollama",
            timeout_seconds=cfg["llm"]["timeout_seconds"], num_ctx=cfg["llm"]["num_ctx"])
        clients[role].telemetry_dir = directory / "llm_responses"
        clients[role].telemetry_role = role
        clients[role].seed = cfg["llm"].get("seed")
        clients[role].model_digest = manifest["model_digest"]
        clients[role].is_live_llm_available()
    options = {"strict_llm": True, "hide_test_results": cfg["self_play"]["hide_test_results"]}
    referee_cfg = cfg["referee"]
    orchestrator = ARESLangGraphOrchestrator(problems=problems, exam_problems=[],
        attacker=AttackerAgent(llm_client=clients["attacker"], blind_mode=cfg["self_play"]["blind_attacker"], **options),
        defender=DefenderAgent(llm_client=clients["defender"], blind_mode=cfg["self_play"]["blind_defender"],
            repair_patch_mode=cfg["self_play"].get("defender_patch_mode","auto"), **options),
        referee=DeterministicReferee(min_broken_tests=referee_cfg["min_broken_tests_for_valid_attack"],
            max_broken_tests=referee_cfg["max_broken_tests_for_valid_attack"],
            timeout_seconds=referee_cfg["execution_timeout_seconds"], execution_backend="docker",
            rewards=referee_cfg.get("rewards"), elo_k_factor=cfg["self_play"].get("elo_k_factor", 32)),
        memory=memory, output_dir=directory / "outputs", checkpoint=checkpoint,
        initial_elo=cfg["self_play"].get("elo_initial_rating", 1200))
    orchestrator.attacker.candidate_budget = cfg["self_play"].get("attacker_candidates", 3)
    orchestrator.defender.repair_budget = cfg["self_play"].get("defender_repairs",3)
    started = time.perf_counter()
    print("Run directory:", directory, flush=True)
    # No HTTP debug logging or full prompts. Existing outputs and checkpoint contain
    # only required code/results/lessons and fingerprint hashes, never API keys.
    try:
        with (directory / ("session_" + uuid.uuid4().hex + ".log")).open("x", encoding="utf-8") as output:
            with contextlib.redirect_stdout(output):
                orchestrator.run_self_play(num_turns=len(problems), exam_interval=0, run_baseline_exam=False)
    finally:
        memory.close()
    metadata = {"runtime_seconds": sum(t.get("runtime_seconds", 0) or 0 for t in orchestrator._turn_records),
                "last_session_seconds": time.perf_counter() - started, "exit_code": 0,
                "model": manifest["model"], "model_digest": manifest["model_digest"],
                "manifest_sha256": identity["manifest_sha256"], "resume_supported": True}
    atomic_json(directory / "run_metadata.json", metadata)
    report(directory)
    print("Completed; reports:", directory, flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true")
    actions.add_argument("--verify-references", action="store_true")
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--resume", metavar="RUN_DIRECTORY")
    actions.add_argument("--report", metavar="RUN_DIRECTORY")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    args = parser.parse_args()
    CONFIG, MANIFEST, VALIDATION = args.config, args.manifest, args.validation
    manifest, problems = check()
    if args.verify_references:
        verify(manifest, problems)
    elif args.run or args.resume:
        run(manifest, resume=args.resume)
    elif args.report:
        report(args.report)
    else:
        print(f"Configuration and fixed {len(problems)}-problem manifest passed. No code execution or LLM calls.")
