# Main ARES durable experiment runner

## Commands

From the repository root:

```powershell
.\.venv\Scripts\python.exe -B experiments/quixbugs_10.py --check
.\.venv\Scripts\python.exe -B experiments/quixbugs_10.py --run
.\.venv\Scripts\python.exe -B experiments/quixbugs_10.py --resume experiment_runs/<original-run-directory>
```

Only --run or --resume can call Ollama. The default is a non-executing check.
The manifest freezes the selected ten existing adapter problems and code/test
hashes. The runner selects precisely those IDs in manifest order, once each.
For a future batch, create a new manifest/config/validation and start a NEW run;
never change an existing batch and expect its checkpoint to resume. The underlying
checkpoint supports arbitrary problem counts, not only ten.

## Commit and recovery boundary

The existing LangGraph orchestrator optionally writes checkpoint.json after each
completed turn. A single atomic replacement commits: turn records, ratings and
counters, next problem index, identity hashes, and the authoritative full local
memory snapshot. A checksum detects accidental corruption. Temporary files are
flushed and fsynced before replacement. OS file locks prevent concurrent graph
execution; locks release on process termination.

Before selecting each turn, an incomplete_turn marker is saved without advancing
the committed cursor or snapshot. A crash may leave newer live SQLite/JSON memory
writes. Resume ignores them: a new memory/session_<uuid> directory is populated
from the committed snapshot and SQLite is reconstructed. Committed turn records
and ratings are restored, then LangGraph starts at the next uncommitted turn.
Interrupted attempts are recorded separately when retried. A callback failure
after commit does not cause the turn to replay. A completed checkpoint can rebuild
outputs and reports without any agent calls.

Checkpoint mode currently requires local_graph, zero exams, and no generated-bug
collector. Normal non-checkpoint main CLI execution remains available unchanged.
The experiment launcher builds the same existing agents/referee/orchestrator
rather than invoking a child CLI, allowing it to attach the checkpoint without
changing scoring or prompts. No existing run directory is deleted or reused for
fresh experiments. Resume uses the original run directory with a new live-memory
session; old sessions remain for inspection.

## Identity and privacy

Resume rejects changed config/manifest hashes, selected normalized problem hashes,
model name/digest, Docker image, agent prompt YAML, and relevant implementation
files. Exact Ollama name/digest is checked before every live availability check;
there is no substitution or heuristic fallback in this launcher. Hash mismatches
require a new experiment, not an override. No full prompts, API keys, environment
values, or authentication headers are included in the checkpoint identity.
The memory snapshot necessarily contains existing lesson text and code diffs.

## Reporting

Each TurnRecord now includes runtime_seconds, attacker_retrieved_memory_ids and
defender_retrieved_memory_ids, separate from cognee_memory_ids (new writes).
A retrieved ID is lesson:<SHA256> of the actual string returned to the agent;
the hash uses checkpoint.fingerprint(text). Equal text has equal IDs even if it
appears in multiple episodes. These are content IDs, not invented database row IDs.
Source lessons can be resolved from the checkpoint memory episode/buffer texts.
No extra retrieval is performed and prompt contents are unchanged.

Runtime measures the successful turn attempt through memory update, excluding
checkpoint commit overhead. Failed attempts and downtime are not included.
Derived CSV/JSON reports are rebuildable after interruption. They contain attack
validity, repair, classification/label provenance, rewards, runtime, and actual
retrieval IDs. Skipped Defender values are null. The existing scoreboard uses
only defended turns for repair/classification rates. Classification labels may
still come from attacker_claim, as in the original scoring implementation.

## Safety and limitations

No long LLM experiment has been run to test checkpointing. Recovery tests use
scripted agents and canned suite results, including a trusted child process that
exits abruptly; no generated Python executes in those tests. Docker backend code
and restrictions are unchanged. Main artifact/setup/test execution remains inside
restricted python:3.11-slim containers; no host fallback exists.

A crash DURING an uncommitted turn retries that whole turn from the last snapshot.
This can repeat LLM requests and Docker tests already performed in that incomplete
turn. Committed turns never repeat. This is completed-turn recovery, not exactly-once
external inference, bit-identical LLM randomness, or mid-node continuation.
A host crash can leave a bounded Docker container to inspect/clean up; the existing
in-container deadline still applies. Hardware/storage failures may corrupt files;
checksum or identity failure stops resume rather than guessing. Keep backups for
important long experiments. This does not make separate imported research runners
resumable, and does not support cross-version checkpoint migration.

Previous smoke runtime was 55.96 seconds; ten turns suggest approximately 9m20s,
with a broad practical estimate of 10-25 minutes, not an upper bound.
