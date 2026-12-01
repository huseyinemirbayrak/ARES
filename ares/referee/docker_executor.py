"""Docker-only execution boundary. No artifact is ever executed by host Python."""

from __future__ import annotations

import math
import os
import subprocess
import uuid


class DockerExecutionError(RuntimeError):
    """Infrastructure failure: abort evaluation rather than scoring an agent loss."""


def resolve_backend(backend: str | None = None) -> str:
    value = backend if backend is not None else os.environ.get("ARES_REFEREE_BACKEND", "docker")
    if value not in ("docker", "disabled"):
        raise ValueError("ARES referee backend must be 'docker' or 'disabled'; host execution is forbidden")
    return value


def run_python(runner: str, payload: str, timeout_seconds: float, backend: str | None = None):
    """Run one test with an in-container deadline and a host Docker watchdog.

    Five seconds of startup/transport grace are separate from the artifact deadline.
    Every exit path force-removes only this invocation's uniquely named container.
    Docker client configuration stays on the host; no environment is forwarded.
    """
    if resolve_backend(backend) != "docker":
        raise DockerExecutionError("Referee execution is disabled; no host fallback exists")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    name = "ares-referee-" + uuid.uuid4().hex
    # The signal deadline includes artifact definition, test setup, call, and serialization.
    # _exit avoids an artifact catching a timeout exception and continuing indefinitely.
    timed_runner = (
        "import signal, os\n"
        "signal.signal(signal.SIGALRM, lambda *_: os._exit(124))\n"
        f"signal.setitimer(signal.ITIMER_REAL, {timeout_seconds!r})\n"
        + runner
    )
    command = [
        "docker", "run", "--rm", "--pull", "never", "--name", name, "-i",
        "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--pids-limit", "64",
        "--memory", "256m", "--memory-swap", "256m", "--cpus", "1",
        "--user", "65534:65534", "--log-driver", "none",
        "--ulimit", "nofile=64:64",
        "python:3.11-slim", "python", "-I", "-B", "-c", timed_runner,
    ]
    try:
        try:
            result = subprocess.run(
                command, input=payload, text=True, encoding="utf-8",
                capture_output=True, timeout=timeout_seconds + 5.0, check=False,
            )
        except subprocess.TimeoutExpired:
            # Killing the Docker CLI does NOT kill its container; finally removes it.
            raise
        except OSError as exc:
            raise DockerExecutionError(f"Docker could not start: {exc}") from exc
        if result.returncode in (125, 126, 127):
            raise DockerExecutionError(f"Docker execution unavailable: {result.stderr.strip()[:1000]}")
        return result
    finally:
        try:
            cleanup = subprocess.run(
                ["docker", "rm", "--force", name], capture_output=True,
                text=True, encoding="utf-8", timeout=10, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DockerExecutionError(f"Cannot confirm cleanup of {name}: {exc}") from exc
        if cleanup.returncode and "No such container" not in cleanup.stderr:
            raise DockerExecutionError(f"Cannot confirm cleanup of {name}: {cleanup.stderr.strip()[:1000]}")
