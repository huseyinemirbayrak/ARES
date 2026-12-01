"""Mocked HTTP responses only: no Ollama, Docker, or generated-code execution."""
import json

import pytest

from ares.agents.llm_client import LocalLLMClient


class Response:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def client(monkeypatch, tmp_path, content, metadata=None, role="defender"):
    requests = []
    def post(url, **kwargs):
        requests.append(kwargs["json"])
        return Response({"message": {"content": content}, **(metadata or {})})
    def forbidden(*args, **kwargs):
        pytest.fail("No model-discovery/network calls allowed")
    monkeypatch.setattr("ares.agents.llm_client.httpx.post", post)
    monkeypatch.setattr("ares.agents.llm_client.httpx.get", forbidden)
    value = LocalLLMClient(mode="ollama", model_name="qwen2.5-coder:3b", num_ctx=4096,
        telemetry_dir=tmp_path, telemetry_role=role, temperature=0.1, seed=42)
    value._server_reachable = True
    return value, requests


def saved(tmp_path, role="defender"):
    files = list((tmp_path / role).glob("*.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text(encoding="utf-8"))


def test_normal_completed_generation_preserves_raw_and_parsed(monkeypatch, tmp_path):
    raw = '  {"patch": {"replacement": "return 1"}}\n'
    value, requests = client(monkeypatch, tmp_path, raw,
        {"done_reason": "stop", "eval_count": 25, "prompt_eval_count": 480})
    result = value.generate_json("SYSTEM_PROMPT_SENTINEL", "USER_PROMPT_SENTINEL", max_output_tokens=512)
    record = saved(tmp_path)
    assert record["raw_response_text"] == raw
    assert record["parsed_response"] == result == {"patch": {"replacement": "return 1"}}
    assert record["parsing_success"] and record["whole_response_json_object"]
    assert not record["json_extraction_required"]
    assert record["done_reason"] == "stop" and record["eval_count"] == 25 and record["prompt_eval_count"] == 480
    assert record["configured_output_token_limit"] == 512
    assert record["request_duration_seconds"] >= 0 and record["error_type"] is None
    assert "SYSTEM_PROMPT_SENTINEL" not in json.dumps(record) and "USER_PROMPT_SENTINEL" not in json.dumps(record)
    assert requests[0]["options"] == {"temperature": 0.1, "num_ctx": 4096, "num_predict": 512, "seed": 42}
    result["patch"]["replacement"] = "caller mutation"
    assert value.last_response_record["parsed_response"]["patch"]["replacement"] == "return 1"
    assert saved(tmp_path)["parsed_response"]["patch"]["replacement"] == "return 1"


def test_output_limit_truncation_retains_incomplete_raw(monkeypatch, tmp_path):
    raw = '{"patch": {"replacement": "unfinished'
    value, _ = client(monkeypatch, tmp_path, raw,
        {"done_reason": "length", "eval_count": 512, "prompt_eval_count": 800})
    assert value.generate_json("system", "user", max_output_tokens=512) is None
    record = saved(tmp_path)
    assert record["done_reason"] == "length" and record["eval_count"] == record["configured_output_token_limit"] == 512
    assert record["raw_response_text"] == raw and record["parsed_response"] is None
    assert not record["parsing_success"] and record["error_type"] == "JSONDecodeError"


def test_malformed_json_preserves_failure(monkeypatch, tmp_path):
    value, _ = client(monkeypatch, tmp_path, "This is not JSON", {"done_reason": "stop"})
    assert value.generate_json("system", "user") is None
    record = saved(tmp_path)
    assert not record["parsing_success"] and record["raw_response_text"] == "This is not JSON"
    assert record["done_reason"] == "stop" and record["error_type"] == "JSONDecodeError"


def test_surrounding_text_is_distinguished_from_extracted_json(monkeypatch, tmp_path):
    raw = 'Explanation first.\n```json\n{"answer": 3}\n```\nDone.'
    value, _ = client(monkeypatch, tmp_path, raw)
    assert value.generate_json("system", "user") == {"answer": 3}
    record = saved(tmp_path)
    assert record["raw_response_text"] == raw and record["parsing_success"]
    assert record["json_extraction_required"] and not record["whole_response_json_object"]


def test_nested_fragment_recovery_does_not_hide_truncation(monkeypatch, tmp_path):
    raw = '{"patch":{"start_line":2},"explanation":"unfinished'
    value, _ = client(monkeypatch, tmp_path, raw, {"done_reason": "length", "eval_count": 512})
    # Existing extraction behavior is unchanged, but the partial response is visible.
    assert value.generate_json("system", "user", max_output_tokens=512) == {"start_line": 2}
    record = saved(tmp_path)
    assert record["parsing_success"] and record["json_extraction_required"]
    assert record["done_reason"] == "length" and record["raw_response_text"] == raw


def test_missing_optional_metadata_is_explicitly_unavailable(monkeypatch, tmp_path):
    value, requests = client(monkeypatch, tmp_path, '{"ok":true}')
    assert value.generate_json("system", "user") == {"ok": True}
    record = saved(tmp_path)
    assert all(record[k] is None for k in ("done_reason", "eval_count", "prompt_eval_count"))
    assert record["configured_output_token_limit"] == requests[0]["options"]["num_predict"] == 768


def test_role_isolation_and_no_credentials_or_request_data(monkeypatch, tmp_path):
    attacker, _ = client(monkeypatch, tmp_path, '{"selection":"ATTACKER_PRIVATE_OUTPUT"}', role="attacker")
    attacker.api_key = "CREDENTIAL_SENTINEL"
    attacker.generate_json("ATTACKER_PRIVATE_PROMPT", "ATTACKER_PRIVATE_MEMORY")
    defender, _ = client(monkeypatch, tmp_path, '{"patch":"DEFENDER_OUTPUT"}', role="defender")
    defender.generate_json("DEFENDER_PROMPT", "DEFENDER_MEMORY")
    attack_record = saved(tmp_path, "attacker")
    defend_record = saved(tmp_path, "defender")
    assert attack_record["role"] == "attacker" and defend_record["role"] == "defender"
    assert "ATTACKER_PRIVATE_OUTPUT" not in json.dumps(defend_record)
    assert "ATTACKER_PRIVATE_PROMPT" not in json.dumps(attack_record)
    assert "ATTACKER_PRIVATE_MEMORY" not in json.dumps(attack_record)
    assert "CREDENTIAL_SENTINEL" not in json.dumps(attack_record)
    assert "DEFENDER_MEMORY" not in json.dumps(defend_record)


def test_each_call_creates_new_record_without_overwriting(monkeypatch, tmp_path):
    value, _ = client(monkeypatch, tmp_path, '{"ok":true}')
    value.generate_json("system", "user");value.generate_json("system", "user")
    files = list((tmp_path / "defender").glob("*.json"))
    assert len(files) == 2
    assert len({json.loads(p.read_text())["request_id"] for p in files}) == 2


def test_telemetry_write_failure_does_not_change_model_result(monkeypatch, tmp_path):
    value, _ = client(monkeypatch, tmp_path, '{"ok":true}')
    blocked = tmp_path / "not_a_directory"
    blocked.write_text("existing file", encoding="utf-8")
    value.telemetry_dir = blocked
    assert value.generate_json("system", "user") == {"ok": True}
    assert value.last_telemetry_error is not None and value.last_response_record["parsing_success"]
    assert blocked.read_text() == "existing file"


def test_persistent_telemetry_requires_role(tmp_path):
    with pytest.raises(ValueError, match="requires an attacker or defender role"):
        LocalLLMClient(telemetry_dir=tmp_path)
