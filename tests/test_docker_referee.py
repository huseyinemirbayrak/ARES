"""No-execution unit tests plus explicitly opted-in trusted Docker smoke tests."""

import json
import os
import subprocess

import pytest

from ares.models import UnitTestCase
from ares.referee import docker_executor as docker
from ares.referee.deterministic_referee import DeterministicReferee, _run_single_test_in_ns


def test_restricted_command_and_stdin(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(docker.subprocess, "run", fake_run)
    docker.run_python("pass", '{"code":"secret artifact"}', 0.5)
    command, options = calls[0]
    for flag, value in {
        "--network": "none", "--cap-drop": "ALL", "--security-opt": "no-new-privileges",
        "--pids-limit": "64", "--memory": "256m", "--cpus": "1",
        "--user": "65534:65534", "--pull": "never", "--memory-swap": "256m",
    }.items():
        assert command[command.index(flag) + 1] == value
    assert "--read-only" in command and "python:3.11-slim" in command
    assert not set(command) & {"-v", "--volume", "--mount", "--env", "-e", "--privileged"}
    assert "secret artifact" not in " ".join(command)
    assert options["input"] == '{"code":"secret artifact"}'
    assert options["timeout"] == 5.5
    assert calls[1][0] == ["docker", "rm", "--force", command[command.index("--name") + 1]]


def test_docker_unavailable_aborts_without_host_fallback(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 125 if command[1] == "run" else 1,
                                           "", "daemon unavailable" if command[1] == "run" else "No such container")

    monkeypatch.setattr(docker.subprocess, "run", fake_run)
    with pytest.raises(docker.DockerExecutionError, match="unavailable"):
        docker.run_python("pass", "{}", 1)
    assert [cmd[:2] for cmd in calls] == [["docker", "run"], ["docker", "rm"]]


def test_watchdog_always_removes_container(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[1] == "run":
            raise subprocess.TimeoutExpired(command, 6)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(docker.subprocess, "run", fake_run)
    with pytest.raises(subprocess.TimeoutExpired):
        docker.run_python("pass", "{}", 1)
    assert calls[-1][:3] == ["docker", "rm", "--force"]


def test_disabled_and_host_backends_cannot_execute(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("No process should start")

    monkeypatch.setattr(docker.subprocess, "run", forbidden)
    monkeypatch.setenv("ARES_REFEREE_BACKEND", "disabled")
    with pytest.raises(docker.DockerExecutionError, match="disabled"):
        _run_single_test_in_ns("def f(): return 1", "f()")
    with pytest.raises(ValueError, match="host execution is forbidden"):
        DeterministicReferee(execution_backend="host")


def test_cleanup_failure_aborts(monkeypatch):
    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0 if command[1] == "run" else 1, "", "access denied")

    monkeypatch.setattr(docker.subprocess, "run", fake_run)
    with pytest.raises(docker.DockerExecutionError, match="cleanup"):
        docker.run_python("pass", "{}", 1)


trusted_docker = pytest.mark.skipif(
    os.environ.get("ARES_TEST_DOCKER") != "1", reason="Trusted Docker smoke tests require ARES_TEST_DOCKER=1"
)


@trusted_docker
def test_trusted_docker_success_failure_runtime_and_setup():
    referee = DeterministicReferee(execution_backend="docker")
    cases = [UnitTestCase(test_id="pass", description="setup", call_expr="twice(value)",
                          setup_code="value = 21", expected_output=42),
             UnitTestCase(test_id="fail", description="wrong expectation", call_expr="twice(2)", expected_output=5),
             UnitTestCase(test_id="error", description="type error", call_expr="twice(None)", expected_output=0)]
    result = referee.execute_test_suite("def twice(x):\n    print('debug')\n    return x * 2\n", cases)
    assert result.passed_count == 1 and result.failed_count == 2 and not result.timed_out
    assert result.test_details[1].error_message == "Expected 5, got 4"
    assert "TypeError" in result.test_details[2].error_message
    assert _run_single_test_in_ns("def f(): return 7", "f()") == 7


@trusted_docker
def test_trusted_docker_timeout_and_next_test():
    referee = DeterministicReferee(timeout_seconds=0.5, execution_backend="docker")
    cases = [UnitTestCase(test_id="hang", description="bounded loop", call_expr="f(True)", expected_output=0),
             UnitTestCase(test_id="next", description="fresh container", call_expr="f(False)", expected_output=3)]
    result = referee.execute_test_suite("def f(hang):\n    while hang:\n        pass\n    return 3\n", cases)
    assert result.timed_out and result.passed_test_ids == ["next"]
    assert "TimeoutExceeded" in result.test_details[0].error_message


@trusted_docker
def test_trusted_docker_restrictions():
    # Trusted inspection script, not an agent artifact. No mounts or network requests.
    runner = """import os, json, socket
status = open('/proc/self/status').read()
try:
    open('/ares_write_probe', 'w')
    readonly = False
except OSError:
    readonly = True
print(json.dumps({'uid': os.getuid(), 'readonly': readonly,
 'caps': [s for s in status.splitlines() if s.startswith('CapEff:')][0].split()[1],
 'privileges': [s for s in status.splitlines() if s.startswith('NoNewPrivs:')][0].split()[1],
 'interfaces': [name for _, name in socket.if_nameindex()],
 'socket': os.path.exists('/var/run/docker.sock'),
 'secret': os.environ.get('ARES_HOST_SECRET')}))
"""
    result = docker.run_python(runner, "", 3, "docker")
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data == {"uid": 65534, "readonly": True, "caps": "0000000000000000",
                    "privileges": "1", "interfaces": ["lo"], "socket": False, "secret": None}
