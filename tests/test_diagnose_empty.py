"""Pure-function tests for scripts/diagnose_empty.py (no network)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "diagnose_empty", Path(__file__).resolve().parent.parent / "scripts" / "diagnose_empty.py"
)
de = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(de)

SYS, USR = "sys prompt", "u" * 3000


def _p(v, model="qwen3.5:9b"):
    return de.build_payload(v, model, SYS, USR, 0.7, 8192)


def test_baseline_matches_repo_payload() -> None:
    p = _p("A")
    assert p["format"] == "json" and p["stream"] is False and p["think"] is False
    assert p["options"] == {"temperature": 0.7, "num_ctx": 8192, "num_predict": min(1792, max(768, 3000 // 4 + 350))}
    assert [m["role"] for m in p["messages"]] == ["system", "user"]
    assert "think" not in _p("A", "qwen2.5-coder:7b")


def test_each_variant_changes_exactly_one_thing() -> None:
    base = _p("A")
    assert "format" not in _p("B") and _p("B")["think"] is False
    assert "think" not in _p("C") and _p("C")["format"] == "json"
    assert _p("D")["options"]["num_predict"] == 4096 and _p("D")["format"] == "json"
    assert "format" not in _p("E") and _p("E")["options"]["num_predict"] == 4096
    f = _p("F")
    assert f["options"]["num_ctx"] == 16384 and f["options"]["num_predict"] == base["options"]["num_predict"]
    assert base["options"]["num_ctx"] == 8192  # builders do not mutate shared state


def _rec(variant, problem, response=None, error=None, wall=1.0):
    r = {"variant": variant, "problem": problem, "repeat": 1, "wall_s": wall}
    if response is not None:
        r["response"] = response
    if error:
        r["error"] = error
    return r


def test_summary_aggregation(tmp_path: Path) -> None:
    good = {"message": {"content": json.dumps({"mutated_code": "def f(): return 1"})},
            "done_reason": "stop", "eval_count": 100, "prompt_eval_count": 500}
    empty = {"message": {"content": ""}, "done_reason": "stop", "eval_count": 3, "prompt_eval_count": 500}
    think_only = {"message": {"content": "", "thinking": "hmm..."}, "done_reason": "length",
                  "eval_count": 1792, "prompt_eval_count": 500}
    raw = tmp_path / "raw.jsonl"
    recs = [_rec("A", "P1", good, wall=2), _rec("A", "P1", empty, wall=4), _rec("A", "P1", think_only, wall=6),
            _rec("B", "P1", good), _rec("B", "P1", good)]
    raw.write_text("".join(json.dumps(r) + "\n" for r in recs))
    rows = de.load_raw(raw)
    a = de.aggregate([r for r in rows if r["variant"] == "A"])
    assert (a["n"], a["empty"], a["json_ok"], a["code_ok"]) == (3, 2, 1, 1)
    assert a["thinking_returned"] == 1 and a["thinking_only"] == 1 and a["empty_with_length_stop"] == 1
    assert a["done_reasons"] == {"stop": 2, "length": 1}
    assert a["mean_wall_s"] == 4 and abs(a["mean_eval_count"] - (100 + 3 + 1792) / 3) < 1e-6
    md = de.summarize(rows)
    assert "2/3" in md and "Variant B" in md and "NOT statistically meaningful" in md


def test_error_record_is_not_counted_as_empty() -> None:
    m = de.compute_metrics({"error": "ReadTimeout: x", "wall_s": 60})
    assert m["empty"] is False and m["has_response"] is False and m["error"]


def test_fisher_p() -> None:
    assert de.fisher_p(15, 0, 0, 15) < 0.001
    assert de.fisher_p(3, 12, 3, 12) == 1.0
