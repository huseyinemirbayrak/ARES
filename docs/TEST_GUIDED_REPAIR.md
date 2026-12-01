# Test-guided repair v3

The bounded main self-play path uses `test-guided-repair-v3`. Attacker selection,
its three-candidate budget, and the independent 1–2/5 Docker gate are unchanged.

Before proposal one, Defender receives the accepted artifact, specification,
visible training tests, measured initial failures, and a bounded trace of the
first failing training call. It must return a short `failure_analysis` and an
explicit `root_cause_hypothesis` together with its patch. These are auditable
diagnostic summaries, not proof that the model found the root cause.

`failure_analysis` accepts substantive text or structured JSON containing observed
input/expected/actual/error or a path explanation. It is normalized to readable
text; the complete original parsed JSON remains in each proposal's `raw_response`.
Empty, unsupported, non-JSON/nonfinite, and obvious unrelated analyses are rejected.
These are structural/relevance checks, not proof that an explanation is correct.
Hypotheses remain mandatory. `defect_location_line` must be an integer within the
review source. The prompt asks how the suspected line/branch causes the measured
mismatch and requests a minimal edit consistent with the hypothesis.

AST-identical/repeated repairs report `unchanged_patch`; duplicate Boolean terms
report their redundancy reason before analysis-format errors. All detected format
errors are also retained separately. Independently tested patches with unchanged
visible observations report `ineffective_patch`, never verified repair success.

Each prompt contains the full available trace rendered as line/return local-value
deltas and branch outcomes. No recorded event is removed by prompt fitting. Retry
feedback refers to unchanged initial observations rather than duplicating them;
unchanged previous patches refer to the source already shown. Complete raw audit
records are retained. A UTF-8 byte-BPE upper bound plus 256 chat-template tokens
and 768 reserved output tokens must fit `num_ctx`. The response reservation is
sent explicitly as Ollama `num_predict`. This bound assumes the configured Qwen
byte-BPE tokenizer and ordinary chat template; no exact tokenizer was queried.
Optional Defender lessons may be omitted with counts recorded in `prompt_budget`.
If required evidence cannot fit, the request aborts with an explicit context error;
no silent trace truncation or model/context substitution occurs. Larger programs,
responses, or custom chat templates may require a separately reviewed profile.

Trace execution uses the same restricted Docker executor and deadline as tests.
It has no mounts, network, host-code fallback, or reference-code input. Line
events record at most eight local variables; if/while predicates record branch
decisions without evaluating their expressions twice. Values are restricted to
bounded primitive/list/tuple summaries. There are at most 64 events and a 6000
character JSON budget before the test-ID wrapper. Artifact stdout is discarded.
Timeouts produce unavailable-trace evidence; Docker infrastructure failures abort.
Tracing is diagnostic and instrumented; scoring always uses uninstrumented code.
Blind mode gets no trace, test calls, or expected outputs.

Three proposals remain the maximum, including invalid responses. AST-identical
or repeated patches, missing analysis/hypotheses, repeated stagnant hypothesis text,
and duplicate Boolean terms are rejected without executing the proposed artifact.
The Boolean check is a narrow syntactic heuristic, not a general equivalence
proof: exotic truthiness, overloaded operations, and indexing side effects may
make superficially redundant expressions meaningful. Calls/attributes/walrus
expressions are excluded from this heuristic. No proposed source is simplified
or fixed by ARES. Substantive patches go through all five Docker tests.

Failed proposals receive the measured failure and whether their predicted fix
was contradicted. The root-cause claim remains unverified. Identical observations
across these training tests mean observed stagnation, not global equivalence.
Proposal history retains raw code, diagnosis, hypothesis, feedback, execution
status, and initial trace evidence. If the final proposal is rejected statically,
scoring uses the last independently tested artifact (or the already-tested attack
if none). `scored_proposal_number` identifies that artifact; every raw proposed
patch remains in `repair_attempts`. The final diagnosis/category remains the last
usable model claim, separately from that artifact selection.

Defender classification now accepts only exact canonical category strings;
unsupported/missing labels become `unknown`. Raw labels and ground-truth
provenance are retained. Unknown never matches a canonical answer. The legacy
Attacker category normalizer remains unchanged. New metrics are additionally
labeled `test_guided_repair_metrics_v4`; older metric fields remain available.
Bug-presence recognition is not root-cause accuracy.

Only visible training expected outputs are provided. No clean implementation,
reference patch, Attacker intent/catalog/private memories, or held-out answers
enter this debugging prompt. Shared host artifacts remain a combined trusted
audit store; role-private retrieval is logical isolation. Trace evidence can be
misleading for reflection-sensitive/adversarial code and is never a scoring oracle.
Training-test feedback cannot demonstrate held-out generalization.

Checkpoints fingerprint the protocol, source, config, manifest, model, and image.
Completed tasks do not repeat; an interrupted task can be retried from its last
committed memory/ratings snapshot, retaining abandoned proposal audit history.
Changed implementations cannot silently resume old fingerprints.

## Fresh one-problem pilot (not launched)

```powershell
.\.venv\Scripts\python.exe -B experiments/quixbugs_10.py --run --config configs/pilot_3b_debugging.yaml --manifest experiments/debug_1b_manifest.json --validation experiments/debug_1b_validation.json
```

The normal real Attacker chooses its own mutations for `find_first_in_sorted`.
Defender only plays if a mutation passes the unchanged independent gate. Fresh
UUID run/memory directories are created by the runner. No known mutation or
repair is embedded in the pilot profile. Exact Qwen model digest, local memory,
4096 context, seed 42, low temperature, and no exams are retained. Context pressure
and deterministic-generation limits still apply. The trusted reference validation
is separate from live model evaluation and does not prove repair capability.
