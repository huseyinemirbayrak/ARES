"""Docker preflight regression tests: no Docker processes, artifacts, or LLM calls."""
import subprocess

import pytest

from experiments.quixbugs_10 import docker_ready


def test_zero_exit_with_daemon_error_and_blank_output_fails_closed(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        assert kwargs["capture_output"] and kwargs["timeout"] == 15
        return subprocess.CompletedProcess(command, 0, "\n", "open //./pipe/docker_engine: Access is denied.\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError) as error:
        docker_ready()
    message = str(error.value)
    assert "return code=0" in message
    assert "stdout='\\n'" in message
    assert "Access is denied" in message
    assert len(calls) == 1  # No image check or run after failed readiness.


def test_linux_with_normal_line_endings_and_image_id_passes(monkeypatch):
    image = "sha256:" + "a" * 64
    results = iter([(0, "linux\r\n", ""), (0, image + "\n", "")])

    def fake_run(command, **kwargs):
        code, stdout, stderr = next(results)
        return subprocess.CompletedProcess(command, code, stdout, stderr)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert docker_ready() == image


@pytest.mark.parametrize("code,stdout,stderr", [
    (1, "linux\n", "daemon failed"),
    (0, "windows\n", ""),
    (0, "\n", ""),
    (0, "linux\n", "daemon access error"),
])
def test_invalid_readiness_is_rejected(monkeypatch, code, stdout, stderr):
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs:
                        subprocess.CompletedProcess(command, code, stdout, stderr))
    with pytest.raises(RuntimeError):
        docker_ready()


@pytest.mark.parametrize("failure", [FileNotFoundError("docker missing"), subprocess.TimeoutExpired("docker", 15)])
def test_missing_or_hung_docker_fails_closed(monkeypatch, failure):
    def fake_run(*args, **kwargs):
        raise failure

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="could not complete"):
        docker_ready()


def test_invalid_image_id_is_rejected(monkeypatch):
    results = iter(["linux\n", "\nnot-an-image-id\n"])
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs:
                        subprocess.CompletedProcess(command, 0, next(results), ""))
    with pytest.raises(RuntimeError, match="invalid image ID"):
        docker_ready()
