"""Opt-in per-call LLM diagnostics (`--log-llm-calls`): fields logged, no prompt text, no behaviour change."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ares.agents import llm_client as llm_mod
from ares.agents.llm_client import DEFAULT_LLM_CALL_LOG, LocalLLMClient, llm_call_phase
from ares.cli import build_parser

SYSTEM = "SYSTEM-PROMPT-SECRET " * 10
USER = "USER-PROMPT-SECRET def f(x):\n    return x + 1\n" * 5


def _ollama_reply(content: str, *, done_reason: str = "stop", thinking: str | None = None) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if thinking is not None:
        message["thinking"] = thinking
    return {
        "message": message,
        "done": True,
        "done_reason": done_reason,
        "eval_count": 123,
        "prompt_eval_count": 456,
    }


class _FakePost:
    """Stand-in for httpx.post that returns canned bodies and remembers payloads."""

    def __init__(self, bodies: list[dict], status: int = 200) -> None:
        self.bodies = list(bodies)
        self.status = status
        self.payloads: list[dict] = []

    def __call__(self, url: str, json: dict | None = None, **_: Any) -> httpx.Response:
        self.payloads.append(json or {})
        body = self.bodies.pop(0) if len(self.bodies) > 1 else self.bodies[0]
        return httpx.Response(self.status, json=body, request=httpx.Request("POST", url))


def _client(tmp_path: Path | None, model: str = "qwen3.5:9b", role: str | None = "attacker") -> LocalLLMClient:
    client = LocalLLMClient(
        provider="ollama",
        model_name=model,
        mode="ollama",
        call_log_path=(tmp_path / "llm_calls.jsonl") if tmp_path else None,
        call_log_role=role,
    )
    client._server_reachable = True  # skip /api/tags probe
    return client


def _records(tmp_path: Path) -> list[dict]:
    path = tmp_path / "llm_calls.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_logging_is_off_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(llm_mod.httpx, "post", _FakePost([_ollama_reply('{"a": 1}')]))
    client = LocalLLMClient(provider="ollama", model_name="qwen3.5:9b", mode="ollama")
    client._server_reachable = True
    assert client.call_log_path is None
    assert client.generate_json(SYSTEM, USER) == {"a": 1}
    assert not (tmp_path / "diagnostics").exists()
    assert list(tmp_path.iterdir()) == []


def test_cli_flag_default_off_and_default_path() -> None:
    parser = build_parser({})
    assert parser.parse_args([]).log_llm_calls is None
    assert parser.parse_args(["--log-llm-calls"]).log_llm_calls == str(DEFAULT_LLM_CALL_LOG)
    assert DEFAULT_LLM_CALL_LOG == Path("diagnostics") / "llm_calls.jsonl"
    assert parser.parse_args(["--log-llm-calls", "x/y.jsonl"]).log_llm_calls == "x/y.jsonl"


def test_successful_call_logs_all_fields_without_prompt_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakePost([_ollama_reply('{"mutated_code": "x"}')])
    monkeypatch.setattr(llm_mod.httpx, "post", fake)
    client = _client(tmp_path)
    assert client.generate_json(SYSTEM, USER) == {"mutated_code": "x"}

    [rec] = _records(tmp_path)
    assert rec["role"] == "attacker"
    assert rec["agent"] == "attacker"
    assert rec["phase"] == "self_play"
    assert rec["model"] == "qwen3.5:9b"
    assert rec["user_prompt_chars"] == len(USER)
    assert rec["system_prompt_chars"] == len(SYSTEM)
    assert rec["done_reason"] == "stop"
    assert rec["content_chars"] == len('{"mutated_code": "x"}')
    assert rec["thinking_chars"] is None
    assert rec["eval_count"] == 123
    assert rec["prompt_eval_count"] == 456
    assert rec["empty"] is False
    assert rec["json_parsed"] is True
    assert rec["error"] is None
    assert rec["http_status"] == 200
    # request settings are recorded as actually sent
    sent = fake.payloads[0]
    assert rec["think"] is False and sent["think"] is False
    assert rec["format"] == "json" == sent["format"]
    assert rec["num_predict"] == sent["options"]["num_predict"]
    assert rec["num_ctx"] == sent["options"]["num_ctx"]
    assert isinstance(rec["duration_s"], float)
    assert "ts" in rec
    # no prompt or response text anywhere in the log
    raw = (tmp_path / "llm_calls.jsonl").read_text(encoding="utf-8")
    assert "SECRET" not in raw
    assert "mutated_code" not in raw


def test_empty_length_reply_with_thinking_is_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reply = _ollama_reply("", done_reason="length", thinking="t" * 777)
    monkeypatch.setattr(llm_mod.httpx, "post", _FakePost([reply]))
    client = _client(tmp_path, role="defender")
    assert client.generate_json(SYSTEM, USER) is None
    assert client.last_error and "Empty LLM response" in client.last_error

    [rec] = _records(tmp_path)
    assert rec["role"] == "defender"
    assert rec["empty"] is True
    assert rec["content_chars"] == 0
    assert rec["thinking_chars"] == 777
    assert rec["done_reason"] == "length"
    assert rec["json_parsed"] is False
    assert "JSONDecodeError" in rec["error"]


def test_think_not_sent_for_non_qwen3_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakePost([_ollama_reply('{"a": 1}')])
    monkeypatch.setattr(llm_mod.httpx, "post", fake)
    _client(tmp_path, model="llama3.1:8b").generate_json(SYSTEM, USER)
    [rec] = _records(tmp_path)
    assert "think" not in fake.payloads[0]
    assert rec["think"] is None


def test_exam_phase_tags_role(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_mod.httpx, "post", _FakePost([_ollama_reply('{"a": 1}')]))
    client = _client(tmp_path, role="defender")
    with llm_call_phase("exam"):
        client.generate_json(SYSTEM, USER)
    client.generate_json(SYSTEM, USER)
    exam, play = _records(tmp_path)
    assert (exam["role"], exam["agent"], exam["phase"]) == ("exam", "defender", "exam")
    assert (play["role"], play["agent"], play["phase"]) == ("defender", "defender", "self_play")
    assert [exam["call_index"], play["call_index"]] == [1, 2]


def test_exam_evaluator_runs_inside_exam_phase(monkeypatch: pytest.MonkeyPatch) -> None:
    from ares.evaluation.exam_evaluator import ExternalExamEvaluator

    seen: list[str | None] = []

    def fake_run(self, *args: Any, **kwargs: Any) -> str:
        seen.append(llm_mod._CALL_PHASE.get())
        return "result"

    monkeypatch.setattr(ExternalExamEvaluator, "_run_exam", fake_run)
    evaluator = ExternalExamEvaluator.__new__(ExternalExamEvaluator)
    assert evaluator.run_exam(0, None, None, None, 1500.0, 1500.0) == "result"
    assert seen == ["exam"]
    assert llm_mod._CALL_PHASE.get() is None


def test_http_error_is_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_mod.httpx, "post", _FakePost([{"error": "bad"}], status=400))
    client = _client(tmp_path)
    assert client.generate_json(SYSTEM, USER) is None
    [rec] = _records(tmp_path)
    assert rec["http_status"] == 400
    assert rec["empty"] is None
    assert rec["json_parsed"] is False
    assert "HTTPStatusError" in rec["error"]


@pytest.mark.parametrize(
    "reply",
    [
        _ollama_reply('{"repaired_code": "y", "is_defective": true}'),
        _ollama_reply("", done_reason="length"),
        _ollama_reply("not json at all"),
        _ollama_reply('noise ```json\n{"a": 2}\n``` tail'),
    ],
)
def test_logging_does_not_change_results_or_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: dict
) -> None:
    plain_fake = _FakePost([reply])
    monkeypatch.setattr(llm_mod.httpx, "post", plain_fake)
    plain = _client(None)
    plain_out = plain.generate_json(SYSTEM, USER)
    plain_err = plain.last_error

    logged_fake = _FakePost([reply])
    monkeypatch.setattr(llm_mod.httpx, "post", logged_fake)
    logged = _client(tmp_path)
    assert logged.generate_json(SYSTEM, USER) == plain_out
    assert logged.last_error == plain_err
    assert logged_fake.payloads == plain_fake.payloads
    assert len(_records(tmp_path)) == 1


def test_unwritable_log_path_does_not_break_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr(llm_mod.httpx, "post", _FakePost([_ollama_reply('{"a": 1}')]))
    client = LocalLLMClient(
        provider="ollama",
        model_name="qwen3.5:9b",
        mode="ollama",
        call_log_path=blocker / "sub" / "log.jsonl",
    )
    client._server_reachable = True
    assert client.generate_json(SYSTEM, USER) == {"a": 1}
