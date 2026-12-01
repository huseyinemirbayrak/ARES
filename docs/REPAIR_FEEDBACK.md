# Accepted-attack repair feedback and static candidate quality

## Why the pilot returned false-clean

The legacy Defender prompt supports both buggy questions and clean controls. With
`hide_test_results`, it receives no independently measured failure information.
Static response validation rejects "defective but unchanged" but accepts "clean
and unchanged". The pilot therefore passed static validation, then failed its one
referee evaluation with no opportunity to revise. This was an incorrect model
claim, not evidence the input passed. That legacy path remains for clean-control
exams and explicit offline baselines.

## Bounded accepted-attack repair protocol

Main bounded self-play now calls `DefenderAgent.repair_candidates`. Its separate
prompt explicitly states this is a known-failing training artifact, not a clean
control. It receives only review code, function specification, allowed training
test definitions, and Defender-only lessons. It never receives the reference
implementation, Attacker selection catalog/history, or private mutation strategy.

There are at most three repair proposals, with no nested static-generation retry.
Malformed JSON, invalid syntax or interface changes consume proposal budget and
receive validation feedback. Every usable patch is run through the existing
restricted Docker referee. A failure returns structured pass counts, timeout/
syntax flags, preservation of previously passing tests, and (unless blind mode)
training test IDs/calls/expected/actual/errors. Blind feedback is aggregate only.
The next prompt includes only the previous own patch and its own feedback.

Stop on five passing tests AND preservation of the originally passing test IDs.
Never replace the model's diagnosis or code with an oracle fix. Raw initial claims,
every patch, received/generated feedback, suite, duration, and final outcome remain
in `DefenderOutput.repair_attempts`/`repair_protocol`. If later proposals are unusable,
the final artifact is the last usable model patch (or original failing review code
if none exists), explicitly unsuccessful, not a synthesized repair. Scoring reuses
the last independently evaluated suite instead of executing that same patch again.
Existing reward/ELO formulas and Docker restrictions are unchanged.

This training protocol deliberately supersedes the old hide-results rule for
repair revision. The external held-out evaluator still uses the legacy `defend`
path and does not invoke this feedback loop. Do not pass held-out evaluation
questions into this training interface. Original training tests already available
to the experiment are not held-out answer keys. No reference patch is disclosed.

## Metrics, memory, and resume

`repair_feedback_metrics_v3` (`bounded-repair-v1`) separately records first-proposal
and final repair counts, initial/final diagnosis recognition, classification label
matches, and proposal cost. Accepted rounds are the denominator, not all Attacker
tasks. Diagnosis recognition means identifying a defect, not independently judging
all natural-language reasoning. Classification still carries the existing
mutation-label provenance and is not independent semantic ground truth.
Per-proposal audit and run reports retain the underlying measured evidence.

Each own repair proposal produces a Defender-only VERIFIED or FAILED lesson.
These are persisted/restored with the authoritative memory snapshot. Attacker
retrieval never reads them; Defender retrieval never reads private candidate lessons.
Role-only exports omit the other role's lessons and the shared audit database.
The trusted application/checkpoint still holds combined audit data: this is logical
prompt/retrieval isolation, not a security boundary between independent host agents.

Repair proposals are journaled under `incomplete_turn.repair_proposals`. Only full
tasks commit records, ratings and memory. A crash retries the incomplete task from
the previous snapshot, retaining abandoned repair/candidate audit history separately.
Committed tasks do not repeat. Fingerprints include new protocol versions and
repair budget; older checkpoints cannot silently resume under changed semantics.

## Complete catalog inspection and quality screens

`experiments/repair_feedback_catalog_audit.json` records all 7/4/16 pre-screen edits
for bitcount/bucketsort/find_first_in_sorted, their diffs represented as source,
quality reasons/ranks, and remaining ranked IDs. Remaining pool counts are 4/3/13.
The pilot's global count initialization/increment and histogram mutations alter
many outputs even though each changes one source line. Local syntax does not
imply local behavioral impact.

New screens reject introduced identity bit updates (`n &= n`), zero-effect
updates, equivalent zero-offset updates, loss of a positive loop-control offset,
and strict-to-inclusive indexed-loop guard changes. The last two are conservative
progress/boundary risk exclusions, not proofs of nontermination for every program.
Conditional boundary edits rank before broad accumulator/initialization edits.
The previously accepted `elif x <= arr[mid]` edit is first in the search catalog;
the observed looping `while lo <= hi` edit is excluded. No tests are executed or
test answers inspected by ranking. Runtime acceptance still requires exactly 1-2/5
failures and integrity checks; no static heuristic can declare a valid attack.
Remaining catalogs can still contain only destructive candidates. Record exhaustion
honestly rather than injecting a known bug or weakening the gate.

## New three-problem pilot (not launched during implementation)

```powershell
.\.venv\Scripts\python.exe -B experiments/quixbugs_10.py --run --config configs/pilot_3b_repair_feedback.yaml --manifest experiments/pilot_3b_manifest.json --validation experiments/pilot_3b_validation.json
```

Use `--check` instead of `--run` for non-executing validation. Resume replaces
`--run` with `--resume "experiment_runs/<printed-directory>"`, keeping profile args.
Exact qwen2.5-coder:3b digest checks, 4096 context, temperature 0.1, seed 42, local
memory, no exams and fresh isolated directories are retained. Prior configurations,
completed experiment data and benchmark results are untouched. First-attempt and
final repair rates need a new live run; scripted tests do not establish LLM quality.

Limitations: three proposals may all fail; five tests cannot prove correctness for
all inputs; static filters trade coverage for safety; large feedback/lesson contexts
may exceed 4096 tokens; API/transport retry counts and token costs are not measured.
Memory may store contradictory model diagnoses, but explicitly labels failed patches
as failed rather than verified fixes. No live LLM experiment was run for verification.
