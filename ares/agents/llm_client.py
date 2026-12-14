"""Local LLM Client supporting Ollama, OpenAI-compatible local servers (LM Studio/vLLM), and Adaptive Local Mode."""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import re
import threading
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import httpx

logger = logging.getLogger(__name__)

_EMBEDDING_MODEL_HINTS = (
    "embed",
    "nomic",
    "bge-",
    "mxbai",
    "minilm",
    "e5-",
    "rerank",
)


def _is_embedding_model(name: str) -> bool:
    """Return True if an Ollama model name looks like an embedding-only model."""
    lowered = name.lower()
    return any(hint in lowered for hint in _EMBEDDING_MODEL_HINTS)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from an LLM response, handling reasoning tags, multi-fence outputs, and nested braces."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise json.JSONDecodeError("Empty LLM response", raw_text, 0)

    # Strip `<think>...</think>` reasoning blocks (e.g., Qwen3 / DeepSeek-R1) when content exists outside them
    stripped_think = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
    if stripped_think:
        cleaned = stripped_think

    # 1. Fast path: entire response is valid JSON
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Check individual fenced code blocks (prefer last block / blocks with ARES payload keys)
    fenced_blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    candidates: list[dict[str, Any]] = []
    for block in reversed(fenced_blocks):
        try:
            obj = json.loads(block.strip())
            if isinstance(obj, dict):
                if "mutated_code" in obj or "repaired_code" in obj:
                    return obj
                candidates.append(obj)
        except json.JSONDecodeError:
            continue

    # 3. Balanced JSONDecoder scan across all '{' positions in raw text
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned, match.start())
            if isinstance(obj, dict):
                if "mutated_code" in obj or "repaired_code" in obj:
                    return obj
                candidates.append(obj)
        except json.JSONDecodeError:
            continue

    if candidates:
        return candidates[0]

    raise json.JSONDecodeError("No valid JSON object found in LLM response", cleaned, 0)


DEFAULT_LLM_CALL_LOG = Path("diagnostics") / "llm_calls.jsonl"

# One resample when Ollama stops at the token budget (done_reason="length") with no parseable JSON.
LENGTH_RETRY_MAX_TOKENS = 1792
LENGTH_RETRY_FACTOR = 1.5


class LLMTruncatedError(ValueError):
    """The model hit `num_predict` (done_reason="length") before finishing a JSON object."""

# Phase of the run the current LLM call belongs to ("exam" while an external exam runs).
_CALL_PHASE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "ares_llm_call_phase", default=None
)
_CALL_LOG_LOCK = threading.Lock()


@contextlib.contextmanager
def llm_call_phase(phase: str) -> Iterator[None]:
    """Tag every LLM call made inside this block with `phase` in the call log."""
    token = _CALL_PHASE.set(phase)
    try:
        yield
    finally:
        _CALL_PHASE.reset(token)


def _append_call_log(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON line; logging must never break or alter an LLM call."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False)
        with _CALL_LOG_LOCK, path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception as exc:  # pragma: no cover - disk errors are only reported
        logger.warning("Could not write LLM call log %s: %s", path, exc)


def infer_llm_provider(
    llm_mode: str,
    base_url: str,
    api_key: str | None = None,
) -> str:
    """Infer whether an endpoint speaks Ollama native API or OpenAI-compatible Chat Completions."""
    mode = llm_mode.strip().lower()
    if mode == "openai_compatible":
        return "openai_compatible"
    if mode == "ollama":
        return "ollama"
    if mode == "adaptive_local":
        return "ollama"

    # mode == "auto": detect OpenAI-compatible URLs / API keys automatically
    url_lower = base_url.strip().rstrip("/").lower()
    if api_key:
        return "openai_compatible"
    if url_lower.endswith("/v1") or "/v1/" in url_lower:
        return "openai_compatible"
    if url_lower.startswith("https://"):
        return "openai_compatible"
    # Non-Ollama local ports (e.g. LM Studio :1234, vLLM :8000, llama.cpp :8080)
    if ":11434" not in url_lower and "ollama" not in url_lower:
        return "openai_compatible"
    return "ollama"


class LocalLLMClient:
    """Client for local/remote LLMs (Ollama / LM Studio / vLLM / OpenAI-compatible) with safe model matching."""

    def __init__(
        self,
        provider: str = "ollama",
        model_name: str = "qwen2.5-coder:7b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.3,
        mode: str = "auto",
        timeout_seconds: float = 60.0,
        api_key: str | None = None,
        num_ctx: int = 8192,
        call_log_path: str | Path | None = None,
        call_log_role: str | None = None,
    ) -> None:
        self.provider = provider.lower()
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.mode = mode.lower()
        self.timeout_seconds = timeout_seconds
        self.num_ctx = max(2048, int(num_ctx))
        if api_key:
            self.api_key: str | None = api_key
        elif self.provider == "ollama":
            self.api_key = None
        else:
            env_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
            self.api_key = env_key if env_key and env_key != "ollama" else None
        self._server_reachable: bool | None = None
        self.last_error: str | None = None
        # Opt-in per-call diagnostics (`--log-llm-calls`); never stores prompt text.
        self.call_log_path: Path | None = Path(call_log_path) if call_log_path else None
        self.call_log_role = call_log_role
        self._call_index = 0
        # Truncation resamples (Ollama only): attempted / produced parseable JSON
        self.length_retries = 0
        self.length_retry_successes = 0

    def _openai_url(self, suffix: str) -> str:
        """Build an OpenAI-compatible endpoint URL without duplicating `/v1`."""
        clean_suffix = suffix.lstrip("/")
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/{clean_suffix}"
        return f"{self.base_url}/v1/{clean_suffix}"

    def _auth_headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def is_live_llm_available(self) -> bool:
        """Check once if the local LLM endpoint is reachable and has a usable chat model."""
        if self.mode == "adaptive_local":
            return False
        if self._server_reachable is not None:
            return self._server_reachable

        try:
            if self.provider == "ollama":
                resp = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
                if resp.status_code == 200:
                    models = resp.json().get("models", [])
                    names = [m.get("name", "") for m in models if m.get("name")]
                    chat_models = [n for n in names if not _is_embedding_model(n)]
                    if not chat_models:
                        self.last_error = (
                            f"Ollama at {self.base_url} has no chat models (found only: {names})."
                        )
                        logger.warning("%s", self.last_error)
                        self._server_reachable = False
                        return False

                    if self.model_name in chat_models:
                        self._server_reachable = True
                        return True
                    # Match `<model>:latest` or tag prefix cleanly
                    for candidate in chat_models:
                        if candidate == f"{self.model_name}:latest" or candidate.split(":")[0] == self.model_name:
                            self.model_name = candidate
                            self._server_reachable = True
                            return True

                    # Fall back ONLY to a verified non-embedding chat model and log a clear warning
                    chosen = chat_models[0]
                    logger.warning(
                        "Configured Ollama model '%s' not found; falling back to chat model '%s' (available: %s).",
                        self.model_name,
                        chosen,
                        chat_models,
                    )
                    self.model_name = chosen
                    self._server_reachable = True
                    return True
                    if self.mode == "auto":
                        alt = httpx.get(
                            self._openai_url("models"),
                            headers=self._auth_headers(),
                            timeout=2.0,
                        )
                        if alt.status_code == 200:
                            self.provider = "openai_compatible"
                            self._server_reachable = True
                            return True
                    self.last_error = f"Ollama endpoint returned HTTP {resp.status_code}"
                    self._server_reachable = False
                    return False
            else:
                resp = httpx.get(
                    self._openai_url("models"),
                    headers=self._auth_headers(),
                    timeout=3.0,
                )
                if resp.status_code == 200:
                    self._server_reachable = True
                    return True
                # Some hosted OpenAI-compatible gateways omit GET /models; allow if key set
                if self.api_key and resp.status_code in (404, 405):
                    self._server_reachable = True
                    return True
                self.last_error = f"OpenAI-compatible endpoint returned HTTP {resp.status_code}"
                self._server_reachable = False
                return False
        except Exception as exc:
            self.last_error = f"LLM endpoint {self.base_url} unreachable: {exc}"
            self._server_reachable = False
        return False

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        """Call local LLM and parse JSON response; returns None if offline or unparseable."""
        if not self.is_live_llm_available():
            return None

        diag: dict[str, Any] | None = None
        if self.call_log_path is not None:
            phase = _CALL_PHASE.get()
            self._call_index += 1
            diag = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "role": "exam" if phase == "exam" else (self.call_log_role or "unknown"),
                "agent": self.call_log_role,
                "phase": phase or "self_play",
                "call_index": self._call_index,
                "provider": self.provider,
                "model": self.model_name,
                "system_prompt_chars": len(system_prompt),
                "user_prompt_chars": len(user_prompt),
                "think": None,
                "format": None,
                "num_predict": None,
                "num_ctx": None,
                "temperature": self.temperature,
                "http_status": None,
                "http_attempts": 0,
                "done_reason": None,
                "content_chars": None,
                "thinking_chars": None,
                "eval_count": None,
                "prompt_eval_count": None,
                "duration_s": None,
                "empty": None,
                "json_parsed": False,
                "error": None,
                "length_retry": False,
                "first_done_reason": None,
                "retry_num_predict": None,
            }
        started = time.monotonic()
        try:
            return self._generate_json(system_prompt, user_prompt, diag)
        finally:
            if diag is not None and self.call_log_path is not None:
                diag["duration_s"] = round(time.monotonic() - started, 3)
                _append_call_log(self.call_log_path, diag)

    def _generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        diag: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        try:
            if self.provider == "ollama":
                est_code_tokens = max(256, len(user_prompt) // 4)
                max_out_tokens = min(1792, max(768, est_code_tokens + 350))
                # Keep num_ctx constant across calls so Ollama never unloads/reloads the model in VRAM!
                payload: dict[str, Any] = {
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "format": "json",
                    "stream": False,
                    "options": {
                        "temperature": self.temperature,
                        "num_ctx": self.num_ctx,
                        "num_predict": max_out_tokens,
                    },
                }
                # Disable chain-of-thought token overhead on Qwen3 hybrid models in strict JSON mode
                base_model = self.model_name.rsplit("/", 1)[-1].lower()
                if base_model.startswith("qwen3"):
                    payload["think"] = False
                if diag is not None:
                    diag["think"] = payload.get("think")
                    diag["format"] = payload.get("format")
                    diag["num_predict"] = max_out_tokens
                    diag["num_ctx"] = self.num_ctx
                resp = self._ollama_post(payload, diag)
                content = resp.json().get("message", {}).get("content", "")
                if diag is not None:
                    _fill_ollama_diag(diag, resp, content)
                    diag["first_done_reason"] = diag["done_reason"]
                self.last_error = None
                try:
                    parsed = extract_json_object(content)
                except json.JSONDecodeError:
                    if _ollama_done_reason(resp) != "length":
                        raise  # unchanged behaviour for every non-truncation failure
                    parsed = self._retry_after_length(payload, max_out_tokens, diag)
                if diag is not None:
                    diag["json_parsed"] = True
                return parsed
            else:
                payload = {
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": self.temperature,
                }
                if diag is not None:
                    diag["http_attempts"] = 1
                resp = httpx.post(
                    self._openai_url("chat/completions"),
                    headers=self._auth_headers(),
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                if diag is not None:
                    diag["http_status"] = resp.status_code
                resp.raise_for_status()
                content = (
                    resp.json()
                    .get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                if diag is not None:
                    _fill_openai_diag(diag, resp, content)
                self.last_error = None
                parsed = extract_json_object(content)
                if diag is not None:
                    diag["json_parsed"] = True
                return parsed
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            if diag is not None:
                diag["error"] = self.last_error[:300]
            logger.warning(
                "LocalLLMClient (%s/%s) call failed: %s",
                self.provider,
                self.model_name,
                self.last_error,
            )
            return None


    def _ollama_post(self, payload: dict[str, Any], diag: dict[str, Any] | None) -> httpx.Response:
        """POST /api/chat with the existing network-error / 5xx retries; raises on HTTP errors."""
        resp = None
        for net_try in range(3):
            if diag is not None:
                diag["http_attempts"] = diag.get("http_attempts", 0) + 1
            try:
                resp = httpx.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                if resp.status_code >= 500 and net_try < 2:
                    time.sleep(3.0 * (net_try + 1))
                    continue
                break
            except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError):
                if net_try == 2:
                    raise
                time.sleep(4.0 * (net_try + 1))
        assert resp is not None
        if diag is not None:
            diag["http_status"] = resp.status_code
        resp.raise_for_status()
        return resp

    def _retry_after_length(
        self,
        payload: dict[str, Any],
        num_predict: int,
        diag: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Resample once after a truncated reply; raise if the retry is unusable too."""
        retry_tokens = min(LENGTH_RETRY_MAX_TOKENS, int(num_predict * LENGTH_RETRY_FACTOR))
        retry_payload = {**payload, "options": {**payload["options"], "num_predict": retry_tokens}}
        self.length_retries += 1
        if diag is not None:
            diag["length_retry"] = True
            diag["retry_num_predict"] = retry_tokens
        logger.info(
            "LocalLLMClient (%s): reply truncated at num_predict=%d; retrying once with %d",
            self.model_name,
            num_predict,
            retry_tokens,
        )
        resp = self._ollama_post(retry_payload, diag)
        content = resp.json().get("message", {}).get("content", "")
        if diag is not None:
            _fill_ollama_diag(diag, resp, content)
        try:
            parsed = extract_json_object(content)
        except json.JSONDecodeError:
            if _ollama_done_reason(resp) == "length" and str(content or "").strip():
                raise LLMTruncatedError(
                    f"truncated (done_reason=length) at num_predict={num_predict} "
                    f"and again on retry at num_predict={retry_tokens}"
                ) from None
            raise
        self.length_retry_successes += 1
        return parsed


def _ollama_done_reason(resp: httpx.Response) -> str | None:
    try:
        return resp.json().get("done_reason")
    except Exception:
        return None


def _text_len(value: Any) -> int | None:
    return len(value) if isinstance(value, str) else None


def _fill_ollama_diag(diag: dict[str, Any], resp: httpx.Response, content: Any) -> None:
    """Copy token counts / stop reason from an Ollama /api/chat reply (never the text)."""
    try:
        body = resp.json()
        message = body.get("message") or {}
        diag["done_reason"] = body.get("done_reason")
        diag["content_chars"] = _text_len(content)
        diag["thinking_chars"] = _text_len(message.get("thinking"))
        diag["eval_count"] = body.get("eval_count")
        diag["prompt_eval_count"] = body.get("prompt_eval_count")
        diag["empty"] = not (content or "").strip() if isinstance(content, str) else True
    except Exception:  # pragma: no cover - diagnostics only
        pass


def _fill_openai_diag(diag: dict[str, Any], resp: httpx.Response, content: Any) -> None:
    """Copy finish reason / usage from an OpenAI-compatible reply (never the text)."""
    try:
        body = resp.json()
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = body.get("usage") or {}
        diag["done_reason"] = choice.get("finish_reason")
        diag["content_chars"] = _text_len(content)
        diag["thinking_chars"] = _text_len(
            message.get("reasoning_content") or message.get("reasoning")
        )
        diag["eval_count"] = usage.get("completion_tokens")
        diag["prompt_eval_count"] = usage.get("prompt_tokens")
        diag["empty"] = not (content or "").strip() if isinstance(content, str) else True
    except Exception:  # pragma: no cover - diagnostics only
        pass
