# Docker referee execution

The main ARES referee now requires the locally available `python:3.11-slim`
image and a running Linux Docker daemon. It never pulls an image automatically.
No generated code executes in host Python. This also applies to agent helper
referees and dataset adapters, including inferred expected outputs.

Each test uses a fresh container, stdin JSON input, no mounts, no forwarded
environment, no network, a read-only root filesystem, UID/GID 65534, dropped
capabilities, no-new-privileges, 64 PIDs, 256 MiB memory/swap limit, and one CPU.
No writable temporary mount is needed. The container interpreter uses `-I -B`.
Docker's normal seccomp isolation remains enabled.

`ARES_REFEREE_BACKEND=docker` is the default for every execution path;
`ARES_REFEREE_BACKEND=disabled` refuses execution. The optional
`DeterministicReferee(execution_backend="docker")` constructor argument overrides
the environment for that instance. No host backend is supported.
The existing YAML `execution_timeout_seconds` continues to control test deadlines.

A Linux signal deadline covers code definition, setup, test call, and result
serialization. A separate host watchdog allows five seconds for Docker startup
and transport, then force-removes the named container. Cleanup has a ten-second
deadline and failures abort evaluation. Ordinary artifact output is discarded;
serialized results above 1 MiB are rejected. Docker startup/cleanup failures raise
`DockerExecutionError` rather than assigning an agent reward. Existing referee
test results, comparisons, and scoring are unchanged. Per-test containers are
slower than the former batch fast path.

Non-executing backend unit tests: `python -B -m pytest -p no:cacheprovider tests/test_docker_referee.py -k "not trusted_docker"`

Trusted smoke tests require explicitly setting `ARES_TEST_DOCKER=1`, then running
`python -B -m pytest -p no:cacheprovider tests/test_docker_referee.py -k trusted_docker`.
These tests execute only fixed snippets, never an LLM or benchmark.

This integration applies only to main ARES. Imported research projects under
`ares/datasets/` have separate execution implementations and are not hardened here.
Containers share the Linux VM kernel; keep Docker Desktop/runtime patched.
AST restrictions remain defense in depth, not a proof of correctness or protection
against fabricated test results from actively adversarial Python introspection.
