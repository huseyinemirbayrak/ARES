# Bounded Attacker tasks and accepted program-repair rounds

Main live-LLM orchestration now uses `AttackerAgent.attack_candidates`, with a
default budget of three candidate proposals per problem. Legacy direct `attack()`
and explicit offline AST baseline behavior remain available for compatibility;
the pilot uses neither offline fallback nor the external exam evaluator.

## Generation and independent gate

The candidate pool is freshly derived from the current clean function using the
existing AST mutator plus deterministic numeric-boundary site edits. Dataset
`candidate_mutations`/known bugs are never selected by this protocol. A localized
integrity filter preserves function interfaces, imports, string literals, statement
structure, and requires one replacement block of at most two normalized source
lines. This is a conservative syntactic locality constraint, not a formal semantic
proof. It can leave no eligible mutation sites; such a task is exhausted honestly.

The live LLM selects a candidate ID from up to twelve available edits, shown as
compact diffs. Invalid/malformed IDs consume proposal budget without executing
code. Selected candidates cannot repeat within a task. The independent Referee
rechecks integrity and the unchanged exactly-one-or-two-of-five rule in Docker.
Feedback reports ineffective 0/5 or destructive 3-5/5 failure counts to the
Attacker. The first valid candidate proceeds immediately to Defender; exhaustion
advances to the next problem. There is no loop chasing a target accepted-round
count. Existing HTTP transport retries can mean more than three HTTP requests.
The protocol deliberately supplies aggregate validation feedback to Attacker even
when `hide_test_results` is enabled; that option still hides results from Defender.

Every completed proposal records its selection, code, strategy, model, measured
failure count and suite result when evaluated, reason, status, and duration.
Generation metadata records budget, pool size, model/digest when supplied by the
launcher, context, temperature, and seed. Token usage and monetary cost are not
currently captured. Blank/invalid model responses are not valid mutations.

## Tasks, rounds, scores, and behavior preservation

A legacy `turn` is a problem TASK, which may exhaust its budget. A self-play ROUND
exists only when a validated attack reaches Defender. Existing reward/ELO formulas
apply once to the final task outcome, not once per rejected intermediate proposal.
Candidate costs remain visible through count, suite history, and runtime.
New `adversarial_repair_metrics_v2` fields distinguish proposal count, Docker-evaluated
candidate count, attempted/exhausted tasks, accepted rounds, and repairs. Legacy
keys retain their old definitions, and legacy tasks without candidate audits are
explicitly counted. Historical files/configurations are not rewritten.

Diagnosis score measures whether Defender correctly recognizes a defect in an
accepted, demonstrably failing program. Repair score independently measures all
five tests passing. Preservation separately checks that all originally passing
tests remain passing. Classification match is retained with label provenance;
dynamic mutation categories are rule/Attacker labels, not independently annotated
semantic ground truth. Passing five tests is not proof of correctness for all inputs.

## Role isolation

All candidate feedback is stored under `attacker_candidate_lessons`, separately
from Defender repair episodes and buffers. Accepted strategies/failure counts are
positive lessons, rejected strategies/reasons are negative lessons. Attacker
retrieval prioritizes accepted lessons using function/AST relevance and permits
negative feedback. These private lessons are never queried by Defender.

Defender receives a problem view with the review code instead of the clean
reference and no pre-authored candidate list. Its prompts contain specification,
permitted test definitions, review code, and its own retrieved lessons, never the
Attacker catalog/history/intent. New Defender lessons contain its own diagnosis,
repair diff, and independently measured repair outcome, not Attacker explanations
or claimed category answers. Defender-only exports omit Attacker candidate lessons,
strategy/feedback fields, the shared audit graph, and shared SQLite/Cognee files.
The trusted application still holds a combined audit checkpoint; this is logical
role-based prompt/retrieval isolation, not separate host processes for each agent.
Use a new isolated run, not legacy memories containing older lesson formats.

## Checkpoint/retry semantics

Completed TASKS (including exhausted tasks) are atomically committed with ratings,
records, and authoritative memory. Candidate attempts are additionally journaled
inside `incomplete_turn` as started/completed. On interruption the task may retry
from its committed boundary; abandoned candidate audit history remains under
`interrupted_attempts`. Only the successful task attempt enters main candidate
totals; abandoned attempts/costs are separately exposed in that audit history.
No completed task replays. Configuration, generation protocol, seed/temperature,
budget, selected problems, model/image and implementation fingerprints prevent
incompatible resume. Historical checkpoints from older implementations cannot
be resumed with changed semantics; their existing reports remain intact.

## Three-problem pilot (not launched during implementation)

The pilot uses the first three previously reference-verified QuixBugs problems,
exact `qwen2.5-coder:3b`, local_graph, Docker, no exams, a three-candidate budget,
4096 context, temperature 0.1 for both roles, and Ollama seed 42. The existing
client output cap remains adaptive 768-1792 tokens. Model/digest checks forbid
substitution. A seed reduces variability but does not promise bit-identical output.

```powershell
.\.venv\Scripts\python.exe -B experiments/quixbugs_10.py --run --config configs/pilot_3b_candidates.yaml --manifest experiments/pilot_3b_manifest.json --validation experiments/pilot_3b_validation.json
```

To resume, replace `--run` with `--resume "experiment_runs/<printed-run-directory>"`
and retain all three profile arguments. For non-executing checks, use `--check`.
The pilot validation file reuses the matching first-three trusted reference test
results from the existing 50-test verification; it is not evidence of live pilot
performance. New directories isolate all results and memories.
