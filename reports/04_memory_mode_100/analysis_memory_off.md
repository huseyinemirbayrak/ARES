# ARES run analysis (read-only)

Outputs: `outputs_mm_off_100` | Memory: `memory_mm_off_100` | turns logged: 100 | progress.json status: finished | retrieval top_k=4, in-context window=6.
Tags: [measured] computed from logs/store; [reconstructed] replay of the repo's retrieval code over stored episodes (injection is NOT logged); [inferred] interpretation.

## Step 0 - how memory is structured (read from code)

[measured, from code] ONE shared store (CogneeMemoryManager, local_graph backend: in-memory dicts, mirrored to SQLite `ares_episodic_graph.sqlite3` and `cognee_portable_graph.json`). There are no separate attacker/defender databases. The unit is an *episode* (one per recorded turn) holding BOTH `attacker_lesson` and `defender_lesson`. A role is selected at retrieval time by which field is read, not by a tag on the item: `retrieve_attacker_memories` reads `attacker_lesson` of all episodes (ranked 0.65*AST-feature Jaccard + 0.35*token Jaccard, +0.25/+0.15 for valid attacks that won/were caught, +0.20 same problem, at most 1 invalid-attack lesson), plus the last 2 `attacker_in_context` lessons. `retrieve_defender_memories` reads `defender_lesson` only from episodes that are valid attacks the defender actually played (+0.25 if repaired, no same-problem bonus), plus the last 2 filtered `defender_in_context` lessons. Output is capped at top_k+2 strings; those strings are what get rendered into the system prompt.
Role-specific side stores: `attacker_strategy_stats` (attacker) and `defender_repair_knowledge` (defender; holds full `verified_repairs[function_name]` code, but this is read only by the offline `adaptive_local` defender, never injected into LLM prompts).
Per-turn logged memory fields: only `cognee_memory_ids` (IDs of nodes WRITTEN that turn). What was RETRIEVED/injected per turn is not logged (no `attacker_memories`/`defender_memories` in the JSONL; LangGraph state held them but is not persisted), so Part 2 injection numbers are reconstructed.

## Part 1 - turn outcomes [measured]

**Outcome categories: overall and per 25-turn window (exclusive categories)**

| Category | Overall (n=100) | T1-25 (n=25) | T26-50 (n=25) | T51-75 (n=25) | T76-100 (n=25) |
|---|---|---|---|---|---|
| A  attacker produced no usable output | 22 (22%) | 6 (24%) | 8 (32%) | 5 (20%) | 3 (12%) |
| B1 rejected: no-op, code identical to original | 9 (9%) | 2 (8%) | 4 (16%) | 2 (8%) | 1 (4%) |
| B2 rejected: no-op, code changed but 0 tests broken | 11 (11%) | 2 (8%) | 3 (12%) | 2 (8%) | 4 (16%) |
| B3 rejected: over-broken (>2 tests) | 11 (11%) | 3 (12%) | 2 (8%) | 3 (12%) | 3 (12%) |
| B4 rejected: syntax error / timeout | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| C  valid attack, defender repaired all tests | 42 (42%) | 12 (48%) | 7 (28%) | 11 (44%) | 12 (48%) |
| D1 valid, not repaired: empty/missing repaired_code | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| D2 valid, not repaired: code unchanged | 3 (3%) | 0 (0%) | 0 (0%) | 2 (8%) | 1 (4%) |
| D3 valid, not repaired: wrong fix (changed, still failing) | 2 (2%) | 0 (0%) | 1 (4%) | 0 (0%) | 1 (4%) |
| B  all rejections (B1-B4) | 31 (31%) | 7 (28%) | 9 (36%) | 7 (28%) | 8 (32%) |
| D  all valid-not-repaired (D1-D3) | 5 (5%) | 0 (0%) | 1 (4%) | 2 (8%) | 2 (8%) |

**Outcome categories per problem**

| Category | TD-001 | TD-002 | TD-003 | TD-004 | TD-005 | TD-006 | TD-007 | TD-008 |
|---|---|---|---|---|---|---|---|---|
| A  attacker produced no usable output | 0 (0%) | 4 (31%) | 3 (23%) | 0 (0%) | 4 (33%) | 4 (33%) | 6 (50%) | 1 (8%) |
| B1 rejected: no-op, code identical to original | 0 (0%) | 0 (0%) | 2 (15%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 7 (58%) |
| B2 rejected: no-op, code changed but 0 tests broken | 0 (0%) | 4 (31%) | 1 (8%) | 0 (0%) | 0 (0%) | 2 (17%) | 2 (17%) | 2 (17%) |
| B3 rejected: over-broken (>2 tests) | 0 (0%) | 0 (0%) | 2 (15%) | 0 (0%) | 2 (17%) | 6 (50%) | 0 (0%) | 1 (8%) |
| B4 rejected: syntax error / timeout | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| C  valid attack, defender repaired all tests | 13 (100%) | 4 (31%) | 5 (38%) | 13 (100%) | 4 (33%) | 0 (0%) | 2 (17%) | 1 (8%) |
| D1 valid, not repaired: empty/missing repaired_code | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| D2 valid, not repaired: code unchanged | 0 (0%) | 1 (8%) | 0 (0%) | 0 (0%) | 2 (17%) | 0 (0%) | 0 (0%) | 0 (0%) |
| D3 valid, not repaired: wrong fix (changed, still failing) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 2 (17%) | 0 (0%) |
| turns on problem | 13 | 13 | 13 | 13 | 12 | 12 | 12 | 12 |

D subset [measured]: of 5 valid-but-not-repaired turns, wrong defect diagnosis (classification_correct=False) in 5; wrong fix (D3) with CORRECT diagnosis in 0. Over ALL 47 defended turns, wrong defect-type diagnosis occurred in 11.

**Defender on defended (valid-attack) turns**

| Window | defended turns | said is_defective=True | defect type correct | repaired all tests |
|---|---|---|---|---|
| T1-25 | 12 | 12 (100%) | 9 (75%) | 12 (100%) |
| T26-50 | 8 | 8 (100%) | 7 (88%) | 7 (88%) |
| T51-75 | 13 | 11 (85%) | 9 (69%) | 11 (85%) |
| T76-100 | 14 | 13 (93%) | 11 (79%) | 12 (86%) |
| overall | 47 | 44 (94%) | 36 (77%) | 42 (89%) |

**Mutation diversity (normalised AST; attacker non-failures only)**

| Problem | attacker outputs | distinct codes | repeats of an earlier code (same problem) | valid attacks | valid attacks repeating an earlier valid code |
|---|---|---|---|---|---|
| MLCQ-TD-001 | 13 | 1 | 12 | 13 | 12 |
| MLCQ-TD-002 | 9 | 5 | 4 | 5 | 2 |
| MLCQ-TD-003 | 10 | 6 | 4 | 5 | 3 |
| MLCQ-TD-004 | 13 | 1 | 12 | 13 | 12 |
| MLCQ-TD-005 | 8 | 6 | 2 | 6 | 2 |
| MLCQ-TD-006 | 8 | 6 | 2 | 0 | 0 |
| MLCQ-TD-007 | 6 | 4 | 2 | 4 | 2 |
| MLCQ-TD-008 | 11 | 5 | 6 | 1 | 0 |
| ALL | 78 | 34 | 44 | 47 | 33 |

[measured] No-ops that merely copy the original code (B1): 9 of 20 no-op rejections, i.e. 9 (12%) of the 78 attacker non-failures.

**Defect-type distribution (attacker-claimed type on non-failures | referee ground truth on defended turns)**

| Defect type | attacker non-failures | defended turns (ground truth) |
|---|---|---|
| empty_or_singleton_debt | 6 | 3 |
| negative_or_zero_edge_debt | 13 | 13 |
| off_by_one_boundary | 44 | 22 |
| precision_or_rounding_debt | 1 | 1 |
| state_accumulation_debt | 7 | 4 |
| tie_breaker_or_duplicate_debt | 7 | 4 |

## Part 2 - memory use

**Final memory store [measured]**

| Item | Value |
|---|---|
| episodes (bundle) | 0 |
| episodes (SQLite, read-only check) | 0 |
| attacker lessons (retrievable) | 0 |
| defender lessons (retrievable: valid + played) | 0 |
| KG nodes / edges | 0 / 0 |
| tracked attack strategies | 0 |
| defender encounters per defect type | {} |
| stored verified full-code repairs | 0 |
| attacker lesson chars (est. tokens) | 0 (~0) |
| defender lesson chars (est. tokens) | 0 (~0) |

**Growth by turn [measured]**

| Up to turn | attacker lessons | defender lessons | att chars | def chars |
|---|---|---|---|---|
| 25 | 0 | 0 | 0 | 0 |
| 50 | 0 | 0 | 0 | 0 |
| 75 | 0 | 0 | 0 | 0 |
| 100 | 0 | 0 | 0 | 0 |

**Injected into prompts per turn [reconstructed]**

| Role | turns | items per prompt | chars per prompt | est. tokens max (of 8192 ctx) |
|---|---|---|---|---|
| attacker | 100 | mean 0.0 / max 0 | mean 0.0 / max 0 | 0 |
| defender | 47 | mean 0.0 / max 0 | mean 0.0 / max 0 | 0 |

Reconstruction check [measured]: rebuilt in-context tails equal the exported bundle's (attacker: True, defender: True). Memory text is only part of the prompt (system prompt, problem, code add more); the repo's own memory_learning_report.json estimates the largest full prompt separately. Ranking is deterministic, so reconstruction is exact unless the repo's retrieval code or config changed since the run.

### Contamination checks

**(1) Role leakage**

| Check | Count |
|---|---|
| stored: defender-style text in an attacker_lesson field | 0 |
| stored: attacker-style text in a defender_lesson field | 0 |
| retrieved by defender but attacker-only/attacker-tagged [reconstructed] | 0 |
| retrieved by attacker but defender-only/defender-tagged [reconstructed] | 0 |
| by design: attacker lessons quoting the Defender's repair strategy | 0 |
| by design: defender lessons carrying the ground-truth defect label | 0 |

[inferred] No leakage found; this is structural because roles are separated by field at retrieval time. The 'by design' rows are real information crossings, not bugs: attackers learn what the defender did, defenders see the category label.

(2) Cross-problem retrieval, attacker [reconstructed]: 0 retrieved items traced to an episode; same problem 0 (n/a), other problem 0 (n/a); of the cross-problem items, AST-Jaccard >=0.5 (structurally similar, ranking intent) 0, <0.5 (noise) 0, via the 'most recent 2' slot (recency, not similarity) 0. (0.5 is my threshold.)

(2) Cross-problem retrieval, defender [reconstructed]: 0 retrieved items traced to an episode; same problem 0 (n/a), other problem 0 (n/a); of the cross-problem items, AST-Jaccard >=0.5 (structurally similar, ranking intent) 0, <0.5 (noise) 0, via the 'most recent 2' slot (recency, not similarity) 0. (0.5 is my threshold.)

**(3) Solution of the current problem already in memory (defender) [reconstructed]**

| Measure | Count |
|---|---|
| defended turns | 47 |
| retrieved memory includes an earlier verified repair of the SAME problem | 0 (0%) |
| ...whose patch diff equals exactly the diff needed to fix THIS mutation | 0 (0%) |
| this exact mutation (normalised) was already seen and repaired earlier [measured] | 32 (68%) |

[inferred] Arena problems repeat (turn_id modulo list length) and memory is shared, so an earlier verified fix of the same problem being retrievable is expected. It means arena win rates are NOT a pure generalisation test; only the external exams (disjoint problems) are.

**(4) Duplicates [measured] (near = token-Jaccard >=0.9 between distinct lesson texts)**

| Role | lessons | exact duplicates | near-duplicate pairs |
|---|---|---|---|
| attacker | 0 | 0 | 0 |
| defender | 0 | 0 | 0 |

Retrieved sets containing >=1 near-duplicate pair [reconstructed]: 0 (out of 147 attacker+defender prompt sets over 100 turns).

**(5) Are rejected / LLM-failed turns written to memory? [measured]**

| Turn category | turns | episodes written | with attacker lesson | with defender lesson | turns with cognee_memory_ids |
|---|---|---|---|---|---|
| A  attacker produced no usable output | 22 | 0 | 0 | 0 | 0 |
| B1 rejected: no-op, code identical to original | 9 | 0 | 0 | 0 | 0 |
| B2 rejected: no-op, code changed but 0 tests broken | 11 | 0 | 0 | 0 | 0 |
| B3 rejected: over-broken (>2 tests) | 11 | 0 | 0 | 0 | 0 |
| C  valid attack, defender repaired all tests | 42 | 0 | 0 | 0 | 0 |
| D2 valid, not repaired: code unchanged | 3 | 0 | 0 | 0 | 0 |
| D3 valid, not repaired: wrong fix (changed, still failing) | 2 | 0 | 0 | 0 | 0 |

README claims: LLM-failed turns produce no memory lesson; rejected attacks write ONLY the attacker lesson. Compare with the table above: that holds iff category A has 0 episodes and categories B1-B4 have 0 defender lessons. [inferred] Rejected attacks do enter memory as attacker 'FAILED ATTACK' lessons (and strategy stats), limited to 1 slot per attacker retrieval.

### Early vs late visits per problem (descriptive, NOT causal: there is no memory-OFF control)

**First 3 vs last 3 visits [measured]**

| Problem | visits | attacker valid (first3) | attacker valid (last3) | defender fix rate of valid (first3) | defender fix rate of valid (last3) |
|---|---|---|---|---|---|
| MLCQ-TD-001 | 13 | 3 (100%) | 3 (100%) | 3 (100%) | 3 (100%) |
| MLCQ-TD-002 | 13 | 0 (0%) | 1 (33%) | 0 (n/a) | 1 (100%) |
| MLCQ-TD-003 | 13 | 1 (33%) | 2 (67%) | 1 (100%) | 2 (100%) |
| MLCQ-TD-004 | 13 | 3 (100%) | 3 (100%) | 3 (100%) | 3 (100%) |
| MLCQ-TD-005 | 12 | 2 (67%) | 2 (67%) | 2 (100%) | 1 (50%) |
| MLCQ-TD-006 | 12 | 0 (0%) | 0 (0%) | 0 (n/a) | 0 (n/a) |
| MLCQ-TD-007 | 12 | 1 (33%) | 2 (67%) | 1 (100%) | 1 (50%) |
| MLCQ-TD-008 | 12 | 1 (33%) | 0 (0%) | 1 (100%) | 0 (n/a) |
| POOLED |  | 11 (46%) | 13 (54%) | 11 (100%) | 11 (85%) |

'attacker valid' denominators are all visits (LLM-failed visits count as not valid). [inferred] Samples of <=3 per cell are tiny. Differences can come from memory, LLM sampling noise, or the problem itself; with no memory-OFF arm they cannot be attributed to memory.

### External exams [measured]

**Exam metrics (%, unseen problems)**

| After turn | n | att valid | att avg broken | def detect | def full repair | def classif | def combined | def avg test pass | clean ctrl pass | false pos | KG nodes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 50 | 40.0 | 1.2 | 78.0 | 70.0 | 72.0 | 71.0 | 91.2 | 96.0 | 4.0 | 0 |
| 50 | 50 | 50.0 | 1.02 | 80.0 | 74.0 | 70.0 | 72.0 | 93.2 | 92.0 | 8.0 | 0 |
| 100 | 50 | 38.0 | 0.9 | 74.0 | 68.0 | 64.0 | 66.0 | 90.8 | 94.0 | 6.0 | 0 |

