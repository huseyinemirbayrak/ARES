"""Verification tests for the disjoint HumanEvalPack arena pool and Exam Pool 65."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

from ares.cli import (
    _sample_problems,
    _validate_manifest_match,
    build_parser,
    load_game_config,
)
from ares.datasets.loader import load_problems
from ares.referee.deterministic_referee import DeterministicReferee

REPO = Path(__file__).resolve().parents[1]
HEP_RAW = REPO / "ares" / "datasets" / "humanevalpack" / "humanevalpack_python.jsonl"
HEP_POOL = REPO / "ares" / "datasets" / "humanevalpack_arena_pool.json"
EXAM_65 = REPO / "ares" / "datasets" / "exam_pool_65.json"


def _normalized_ast_hash(code: str) -> str:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.name = "__fn__"
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()[:16]


def test_humanevalpack_raw_has_all_164_python_tasks() -> None:
    rows = [json.loads(line) for line in HEP_RAW.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 164
    assert {r["task_id"] for r in rows} == {f"Python/{i}" for i in range(164)}


def test_disjoint_pools_and_aliases() -> None:
    arena = load_problems("humanevalpack")
    exam = load_problems("exam_pool_65")
    assert len(arena) >= 100
    assert len(exam) == 65
    assert all(len(p.test_cases) == 5 for p in arena)
    assert all(len(p.test_cases) == 5 for p in exam)
    assert all(len(p.candidate_mutations) >= 1 for p in exam)

    # Disjoint by ID, function name, and normalized AST
    assert not ({p.problem_id for p in arena} & {p.problem_id for p in exam})
    assert not ({p.function_name for p in arena} & {p.function_name for p in exam})
    assert not ({_normalized_ast_hash(p.clean_code) for p in arena} & {_normalized_ast_hash(p.clean_code) for p in exam})

    # Exam Pool 65 contains all 8 MLCQ + 40 QuixBugs + 12 Agent-Green + 5 CleanVul
    prefixes = {
        "MLCQ-": sum(1 for p in exam if p.problem_id.startswith("MLCQ-")),
        "QUIX-": sum(1 for p in exam if p.problem_id.startswith("QUIX-")),
        "AGREEN-": sum(1 for p in exam if p.problem_id.startswith("AGREEN-")),
        "CLNVUL-": sum(1 for p in exam if p.problem_id.startswith("CLNVUL-")),
    }
    assert prefixes == {"MLCQ-": 8, "QUIX-": 40, "AGREEN-": 12, "CLNVUL-": 5}


def test_game_config_and_deterministic_sampling() -> None:
    cfg = load_game_config()
    ds = cfg["datasets"]
    assert "humanevalpack_arena_pool.json" in ds["self_play_dataset_path"]
    assert "exam_pool_65.json" in ds["external_exam_dataset_path"]
    assert ds["arena_sample_size"] == 100
    assert ds["exam_sample_size"] == 50

    args = build_parser(cfg).parse_args([])
    assert args.arena_sample_size == 100
    assert args.exam_sample_size == 50

    arena_pool = load_problems(path=HEP_POOL)
    exam_pool = load_problems(path=EXAM_65)

    a1 = _sample_problems(arena_pool, 100, 42, "arena")
    a2 = _sample_problems(arena_pool, 100, 42, "arena")
    a3 = _sample_problems(arena_pool, 100, 99, "arena")
    assert [p.problem_id for p in a1] == [p.problem_id for p in a2]
    assert len({p.problem_id for p in a1}) == 100
    assert [p.problem_id for p in a1] != [p.problem_id for p in a3]

    e1 = _sample_problems(exam_pool, 50, 42, "exam")
    e2 = _sample_problems(exam_pool, 50, 42, "exam")
    e3 = _sample_problems(exam_pool, 50, 99, "exam")
    assert [p.problem_id for p in e1] == [p.problem_id for p in e2]
    assert len({p.problem_id for p in e1}) == 50
    assert [p.problem_id for p in e1] != [p.problem_id for p in e3]

    # Small pool / 0 returns everything untouched
    assert len(_sample_problems(exam_pool, 0, 42, "exam")) == 65
    assert len(_sample_problems(exam_pool[:5], 50, 42, "exam")) == 5
    with pytest.raises(ValueError, match="sample size"):
        _sample_problems(exam_pool, -1, 42, "exam")


def test_manifest_locks_sampling_settings() -> None:
    base = {
        "arena_sample_size": 100,
        "exam_sample_size": 50,
        "sample_seed": 42,
    }
    assert _validate_manifest_match(base, dict(base)) == []
    assert _validate_manifest_match(base, {**base, "sample_seed": 7})
    assert _validate_manifest_match(base, {**base, "arena_sample_size": 50})
    assert _validate_manifest_match(base, {**base, "exam_sample_size": 65})


def test_spot_check_sample_executes_cleanly_under_referee() -> None:
    ref = DeterministicReferee(min_broken_tests=1, max_broken_tests=2, timeout_seconds=3.0)
    arena_sample = _sample_problems(load_problems("humanevalpack"), 5, 42, "arena")
    exam_sample = _sample_problems(load_problems("exam_pool_65"), 5, 42, "exam")
    for p in arena_sample + exam_sample:
        res = ref.execute_test_suite(p.clean_code, p.test_cases)
        assert res.syntax_valid and not res.timed_out and res.failed_count == 0, p.problem_id
    for p in exam_sample:
        mut = p.candidate_mutations[0]
        ms = ref.execute_test_suite(mut.mutated_code, p.test_cases)
        assert ms.syntax_valid and not ms.timed_out and ms.failed_count >= 1, p.problem_id
