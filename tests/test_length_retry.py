"""One resample after an Ollama reply truncated at num_predict (done_reason="length")."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ares.agents import llm_client as llm_mod
from ares.agents.attacker import AttackerAgent
from ares.agents.defender import DefenderAgent
from ares.agents.llm_client import LocalLLMClient
from ares.datasets.loader import load_problems
from ares.memory.cognee_memory import CogneeMemoryManager
from ares.orchestrator.langgraph_engine import ARESLangGraphOrchestrator
from ares.referee.deterministic_referee import DeterministicReferee

SYSTEM = "system prompt"
SHORT_USER = "x" * 400  # -> num_predict 768 (floor), retry 1152
LONG_USER = "y" * 4600  # -> num_predict 1150 + 350 = 1500, retry capped at 1792

GOOD = '{"mutated_code": "def f(x):\\n    return x - 1"}'
TRUNCATED = '{"mutated_code": "def f(x):\\n    return x - 1", "explanation": "No, wait. Let me re-eval'


def _reply(content: str, done_reason: str = "stop", eval_count: int = 100) -> dict:
    return {
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": done_reason,
        "eval_count": eval_count,
        "prompt_eval_count": 50,
    }


class _Script:
    """httpx.post stand-in returning scripted replies in order; records every payload."""

    def __init__(self, *bodies: dict, status: int = 200) -> None:
        self.bodies = list(bodies)
        self.status = status
        self.payloads: list[dict] = []

    def __call__(self, url: str, json: dict | None = None, **_: Any) -> httpx.Response:
        self.payloads.append(json or {})
        if not self.bodies:
            raise AssertionError("more LLM calls than scripted")
        return httpx.Response(self.status, json=self.bodies.pop(0), request=httpx.Request("POST", url))


def _client(tmp_path: Path | None = None, model: str = "qwen3.5:9b") -> LocalLLMClient:
    client = LocalLLMClient(
        provider="ollama",
        model_name=model,
        mode="ollama",
        call_log_path=(tmp_path / "calls.jsonl") if tmp_path else None,
        call_log_role="attacker",
    )
    client._server_reachable = True
    return client


def _log(tmp_path: Path) -> list[dict]:
    return [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]


def _install(monkeypatch: pytest.MonkeyPatch, script: _Script) -> _Script:
    monkeypatch.setattr(llm_mod.httpx, "post", script)
    return script


# --- length simulation + successful retry -----------------------------------------------------


def test_truncated_reply_is_retried_once_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _install(
        monkeypatch, _Script(_reply(TRUNCATED, "length", 768), _reply(GOOD, "stop", 120))
    )
    client = _client(tmp_path)
    assert client.generate_json(SYSTEM, SHORT_USER) == json.loads(GOOD)
    assert client.last_error is None
    assert (client.length_retries, client.length_retry_successes) == (1, 1)

    first, retry = script.payloads
    assert first["options"]["num_predict"] == 768
    assert retry["options"]["num_predict"] == 1152  # 1.5 x 768
    # Only num_predict changes: same messages, think, format, temperature, num_ctx
    assert {k: v for k, v in retry.items() if k != "options"} == {
        k: v for k, v in first.items() if k != "options"
    }
    assert retry["think"] is False and retry["format"] == "json"
    assert {k: v for k, v in retry["options"].items() if k != "num_predict"} == {
        k: v for k, v in first["options"].items() if k != "num_predict"
    }

    [rec] = _log(tmp_path)
    assert rec["length_retry"] is True
    assert rec["first_done_reason"] == "length"
    assert rec["done_reason"] == "stop"
    assert rec["num_predict"] == 768 and rec["retry_num_predict"] == 1152
    assert rec["json_parsed"] is True and rec["error"] is None
    assert rec["http_attempts"] == 2


def test_retry_budget_is_capped_at_1792(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _install(monkeypatch, _Script(_reply(TRUNCATED, "length"), _reply(GOOD)))
    _client().generate_json(SYSTEM, LONG_USER)
    assert [p["options"]["num_predict"] for p in script.payloads] == [1500, 1792]


# --- failed retry -----------------------------------------------------------------------------


def test_retry_truncated_again_fails_with_clear_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _install(
        monkeypatch, _Script(_reply(TRUNCATED, "length"), _reply(TRUNCATED, "length"))
    )
    client = _client(tmp_path)
    assert client.generate_json(SYSTEM, SHORT_USER) is None
    assert len(script.payloads) == 2  # never a second retry
    assert (client.length_retries, client.length_retry_successes) == (1, 0)
    assert client.last_error is not None
    assert "truncated (done_reason=length)" in client.last_error
    assert "char 0" not in client.last_error
    assert client.last_error.startswith("LLMTruncatedError")

    [rec] = _log(tmp_path)
    assert rec["length_retry"] is True and rec["first_done_reason"] == "length"
    assert rec["done_reason"] == "length" and rec["json_parsed"] is False
    assert "truncated (done_reason=length)" in rec["error"]


def test_retry_that_stops_but_is_not_json_keeps_parse_error(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _install(monkeypatch, _Script(_reply(TRUNCATED, "length"), _reply("plain prose", "stop")))
    client = _client()
    assert client.generate_json(SYSTEM, SHORT_USER) is None
    assert len(script.payloads) == 2
    assert (client.length_retries, client.length_retry_successes) == (1, 0)
    assert client.last_error.startswith("JSONDecodeError: No valid JSON object")


def test_retry_http_error_counts_as_failed_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    def post(url: str, json: dict | None = None, **_: Any) -> httpx.Response:
        calls.append(json or {})
        req = httpx.Request("POST", url)
        if len(calls) == 1:
            return httpx.Response(200, json=_reply(TRUNCATED, "length"), request=req)
        return httpx.Response(400, json={"error": "bad"}, request=req)

    monkeypatch.setattr(llm_mod.httpx, "post", post)
    client = _client()
    assert client.generate_json(SYSTEM, SHORT_USER) is None
    assert len(calls) == 2
    assert (client.length_retries, client.length_retry_successes) == (1, 0)
    assert client.last_error.startswith("HTTPStatusError")


def test_retry_is_limited_to_one_per_call_but_each_call_may_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = _install(
        monkeypatch,
        _Script(
            _reply(TRUNCATED, "length"),
            _reply(TRUNCATED, "length"),  # call 1: retry also truncated -> give up
            _reply(TRUNCATED, "length"),
            _reply(GOOD),  # call 2: retry succeeds
        ),
    )
    client = _client()
    assert client.generate_json(SYSTEM, SHORT_USER) is None
    assert client.generate_json(SYSTEM, SHORT_USER) == json.loads(GOOD)
    assert len(script.payloads) == 4
    # retries never compound: every retry uses 1.5 x the original budget
    assert [p["options"]["num_predict"] for p in script.payloads] == [768, 1152, 768, 1152]
    assert (client.length_retries, client.length_retry_successes) == (2, 1)


# --- empty replies keep their own message -----------------------------------------------------


def test_empty_reply_keeps_empty_message(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _install(monkeypatch, _Script(_reply("", "stop")))
    client = _client()
    assert client.generate_json(SYSTEM, SHORT_USER) is None
    assert len(script.payloads) == 1
    assert "Empty LLM response" in client.last_error
    assert client.length_retries == 0


def test_empty_length_reply_is_retried_and_stays_marked_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, _Script(_reply("", "length"), _reply("", "length")))
    client = _client(tmp_path)
    assert client.generate_json(SYSTEM, SHORT_USER) is None
    assert (client.length_retries, client.length_retry_successes) == (1, 0)
    assert "Empty LLM response" in client.last_error
    assert "truncated" not in client.last_error
    [rec] = _log(tmp_path)
    assert rec["empty"] is True and rec["length_retry"] is True


# --- backward compatibility: nothing else changes ----------------------------------------------


@pytest.mark.parametrize(
    ("reply", "expected", "error_prefix"),
    [
        (_reply(GOOD, "stop"), json.loads(GOOD), None),
        # complete JSON even though the budget ran out: used as-is, no retry
        (_reply(GOOD, "length"), json.loads(GOOD), None),
        (_reply("plain prose", "stop"), None, "JSONDecodeError: No valid JSON object"),
        (_reply(TRUNCATED, "stop"), None, "JSONDecodeError"),
        (_reply(TRUNCATED, None), None, "JSONDecodeError"),
    ],
)
def test_no_retry_unless_length_and_unparseable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reply: dict,
    expected: Any,
    error_prefix: str | None,
) -> None:
    script = _install(monkeypatch, _Script(reply))
    client = _client(tmp_path)
    assert client.generate_json(SYSTEM, SHORT_USER) == expected
    assert len(script.payloads) == 1
    assert client.length_retries == 0
    if error_prefix is None:
        assert client.last_error is None
    else:
        assert client.last_error.startswith(error_prefix)
    [rec] = _log(tmp_path)
    assert rec["length_retry"] is False
    assert rec["first_done_reason"] == reply["done_reason"]
    assert rec["retry_num_predict"] is None


def test_http_error_on_first_call_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _install(monkeypatch, _Script({"error": "bad"}, status=400))
    client = _client()
    assert client.generate_json(SYSTEM, SHORT_USER) is None
    assert len(script.payloads) == 1
    assert client.length_retries == 0


def test_non_qwen3_model_still_sends_no_think(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _install(monkeypatch, _Script(_reply(TRUNCATED, "length"), _reply(GOOD)))
    _client(model="llama3.1:8b").generate_json(SYSTEM, SHORT_USER)
    assert all("think" not in p for p in script.payloads)


def test_openai_compatible_length_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    def post(url: str, json: dict | None = None, **_: Any) -> httpx.Response:
        calls.append(json or {})
        body = {"choices": [{"message": {"content": TRUNCATED}, "finish_reason": "length"}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(llm_mod.httpx, "post", post)
    client = LocalLLMClient(provider="openai_compatible", model_name="m", mode="openai_compatible")
    client._server_reachable = True
    assert client.generate_json(SYSTEM, SHORT_USER) is None
    assert len(calls) == 1 and client.length_retries == 0


def test_counters_work_without_call_log(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _Script(_reply(TRUNCATED, "length"), _reply(GOOD)))
    client = _client(None)
    assert client.call_log_path is None
    assert client.generate_json(SYSTEM, SHORT_USER) == json.loads(GOOD)
    assert (client.length_retries, client.length_retry_successes) == (1, 1)


# --- counters in progress.json / scoreboard_summary.json --------------------------------------


def _orch(tmp_path: Path, shared: bool = False) -> ARESLangGraphOrchestrator:
    att_llm = LocalLLMClient(mode="adaptive_local")
    def_llm = att_llm if shared else LocalLLMClient(mode="adaptive_local")
    return ARESLangGraphOrchestrator(
        problems=load_problems(exam=False)[:4],
        exam_problems=load_problems(exam=True)[:2],
        attacker=AttackerAgent(llm_client=att_llm, hide_test_results=True),
        defender=DefenderAgent(llm_client=def_llm, hide_test_results=True),
        referee=DeterministicReferee(min_broken_tests=1, max_broken_tests=2),
        memory=CogneeMemoryManager(store_dir=tmp_path / "mem", backend="local_graph"),
        output_dir=tmp_path / "out",
    )


def _bump_each_turn(orch: ARESLangGraphOrchestrator, seen: list[dict]) -> None:
    """Simulate one retry per turn on the attacker client (and a success on odd turns)."""
    progress = orch.output_dir / "progress.json"

    def hook(rec: Any) -> None:
        if progress.exists():
            seen.append(json.loads(progress.read_text()))
        client = orch.attacker.llm_client
        client.length_retries += 1
        if rec.turn_id % 2:
            client.length_retry_successes += 1

    orch.on_turn_complete = hook


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_counters_are_written_to_progress_and_scoreboard(tmp_path: Path) -> None:
    orch = _orch(tmp_path)
    seen: list[dict] = []
    _bump_each_turn(orch, seen)
    sb = orch.run_self_play(num_turns=3, exam_interval=0, run_baseline_exam=False)
    assert (sb["llm_length_retries"], sb["llm_length_retry_successes"]) == (3, 2)
    saved = _json(tmp_path / "out" / "scoreboard_summary.json")
    assert (saved["llm_length_retries"], saved["llm_length_retry_successes"]) == (3, 2)
    prog = _json(tmp_path / "out" / "progress.json")
    assert (prog["llm_length_retries"], prog["llm_length_retry_successes"]) == (3, 2)
    assert prog["status"] == "finished"
    # progress.json is refreshed every turn, not only at the end
    assert [p["llm_length_retries"] for p in seen] == [0, 1, 2]


def test_counters_are_zero_without_retries(tmp_path: Path) -> None:
    sb = _orch(tmp_path).run_self_play(num_turns=2, exam_interval=0, run_baseline_exam=False)
    assert (sb["llm_length_retries"], sb["llm_length_retry_successes"]) == (0, 0)
    prog = _json(tmp_path / "out" / "progress.json")
    assert (prog["llm_length_retries"], prog["llm_length_retry_successes"]) == (0, 0)


def test_shared_client_is_counted_once(tmp_path: Path) -> None:
    orch = _orch(tmp_path, shared=True)
    orch.attacker.llm_client.length_retries = 4
    orch.attacker.llm_client.length_retry_successes = 3
    # counts accumulated before the run do not belong to it
    sb = orch.run_self_play(num_turns=1, exam_interval=0, run_baseline_exam=False)
    assert (sb["llm_length_retries"], sb["llm_length_retry_successes"]) == (0, 0)
    orch.defender.llm_client.length_retries += 2  # same object as the attacker's
    assert orch._llm_length_retry_counters()["llm_length_retries"] == 2


def test_counters_continue_on_resume(tmp_path: Path) -> None:
    first = _orch(tmp_path)
    _bump_each_turn(first, [])
    first.run_self_play(num_turns=2, exam_interval=0, run_baseline_exam=False)
    assert _json(tmp_path / "out" / "progress.json")["llm_length_retries"] == 2

    resumed = _orch(tmp_path)  # fresh process: client counters start at 0
    _bump_each_turn(resumed, [])
    sb = resumed.run_self_play(
        num_turns=4, exam_interval=0, run_baseline_exam=False, resume=True
    )
    assert (sb["llm_length_retries"], sb["llm_length_retry_successes"]) == (4, 2)
    prog = _json(tmp_path / "out" / "progress.json")
    assert (prog["llm_length_retries"], prog["llm_length_retry_successes"]) == (4, 2)


def test_resume_of_old_run_without_counters_starts_at_zero(tmp_path: Path) -> None:
    first = _orch(tmp_path)
    first.run_self_play(num_turns=1, exam_interval=0, run_baseline_exam=False)
    path = tmp_path / "out" / "progress.json"
    old = _json(path)
    old.pop("llm_length_retries")
    old.pop("llm_length_retry_successes")
    path.write_text(json.dumps(old))

    sb = _orch(tmp_path).run_self_play(
        num_turns=2, exam_interval=0, run_baseline_exam=False, resume=True
    )
    assert (sb["llm_length_retries"], sb["llm_length_retry_successes"]) == (0, 0)
