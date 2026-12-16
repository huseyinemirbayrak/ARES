# ARES run analysis (read-only)

Outputs: `outputs_fix_on_100` | Memory: `memory_fix_on_100` | turns logged: 100 | progress.json status: finished | retrieval top_k=4, in-context window=6.
Tags: [measured] computed from logs/store; [reconstructed] replay of the repo's retrieval code over stored episodes (injection is NOT logged); [inferred] interpretation.

## Step 0 - how memory is structured (read from code)

[measured, from code] ONE shared store (CogneeMemoryManager, local_graph backend: in-memory dicts, mirrored to SQLite `ares_episodic_graph.sqlite3` and `cognee_portable_graph.json`). There are no separate attacker/defender databases. The unit is an *episode* (one per recorded turn) holding BOTH `attacker_lesson` and `defender_lesson`. A role is selected at retrieval time by which field is read, not by a tag on the item: `retrieve_attacker_memories` reads `attacker_lesson` of all episodes (ranked 0.65*AST-feature Jaccard + 0.35*token Jaccard, +0.25/+0.15 for valid attacks that won/were caught, +0.20 same problem, at most 1 invalid-attack lesson), plus the last 2 `attacker_in_context` lessons. `retrieve_defender_memories` reads `defender_lesson` only from episodes that are valid attacks the defender actually played (+0.25 if repaired, no same-problem bonus), plus the last 2 filtered `defender_in_context` lessons. Output is capped at top_k+2 strings; those strings are what get rendered into the system prompt.
Role-specific side stores: `attacker_strategy_stats` (attacker) and `defender_repair_knowledge` (defender; holds full `verified_repairs[function_name]` code, but this is read only by the offline `adaptive_local` defender, never injected into LLM prompts).
Per-turn logged memory fields: only `cognee_memory_ids` (IDs of nodes WRITTEN that turn). What was RETRIEVED/injected per turn is not logged (no `attacker_memories`/`defender_memories` in the JSONL; LangGraph state held them but is not persisted), so Part 2 injection numbers are reconstructed.

## Part 1 - turn outcomes [measured]

**Outcome categories: overall and per 25-turn window (exclusive categories)**

| Category | Overall (n=100) | T1-25 (n=25) | T26-50 (n=25) | T51-75 (n=25) | T76-100 (n=25) |
|---|---|---|---|---|---|
| A  attacker produced no usable output | 2 (2%) | 2 (8%) | 0 (0%) | 0 (0%) | 0 (0%) |
| B1 rejected: no-op, code identical to original | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| B2 rejected: no-op, code changed but 0 tests broken | 14 (14%) | 5 (20%) | 5 (20%) | 3 (12%) | 1 (4%) |
| B3 rejected: over-broken (>2 tests) | 19 (19%) | 5 (20%) | 7 (28%) | 5 (20%) | 2 (8%) |
| B4 rejected: syntax error / timeout | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| C  valid attack, defender repaired all tests | 59 (59%) | 13 (52%) | 12 (48%) | 17 (68%) | 17 (68%) |
| D1 valid, not repaired: empty/missing repaired_code | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| D2 valid, not repaired: code unchanged | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| D3 valid, not repaired: wrong fix (changed, still failing) | 6 (6%) | 0 (0%) | 1 (4%) | 0 (0%) | 5 (20%) |
| B  all rejections (B1-B4) | 33 (33%) | 10 (40%) | 12 (48%) | 8 (32%) | 3 (12%) |
| D  all valid-not-repaired (D1-D3) | 6 (6%) | 0 (0%) | 1 (4%) | 0 (0%) | 5 (20%) |

**Outcome categories per problem**

| Category | TD-001 | TD-002 | TD-003 | TD-004 | TD-005 | TD-006 | TD-007 | TD-008 |
|---|---|---|---|---|---|---|---|---|
| A  attacker produced no usable output | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (8%) | 0 (0%) | 1 (8%) |
| B1 rejected: no-op, code identical to original | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| B2 rejected: no-op, code changed but 0 tests broken | 3 (23%) | 1 (8%) | 2 (15%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 8 (67%) |
| B3 rejected: over-broken (>2 tests) | 0 (0%) | 0 (0%) | 7 (54%) | 0 (0%) | 4 (33%) | 8 (67%) | 0 (0%) | 0 (0%) |
| B4 rejected: syntax error / timeout | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| C  valid attack, defender repaired all tests | 10 (77%) | 12 (92%) | 4 (31%) | 13 (100%) | 8 (67%) | 0 (0%) | 11 (92%) | 1 (8%) |
| D1 valid, not repaired: empty/missing repaired_code | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| D2 valid, not repaired: code unchanged | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| D3 valid, not repaired: wrong fix (changed, still failing) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 3 (25%) | 1 (8%) | 2 (17%) |
| turns on problem | 13 | 13 | 13 | 13 | 12 | 12 | 12 | 12 |

D subset [measured]: of 6 valid-but-not-repaired turns, wrong defect diagnosis (classification_correct=False) in 4; wrong fix (D3) with CORRECT diagnosis in 2. Over ALL 65 defended turns, wrong defect-type diagnosis occurred in 12.

**Defender on defended (valid-attack) turns**

| Window | defended turns | said is_defective=True | defect type correct | repaired all tests |
|---|---|---|---|---|
| T1-25 | 13 | 13 (100%) | 10 (77%) | 13 (100%) |
| T26-50 | 13 | 13 (100%) | 11 (85%) | 12 (92%) |
| T51-75 | 17 | 17 (100%) | 14 (82%) | 17 (100%) |
| T76-100 | 22 | 22 (100%) | 18 (82%) | 17 (77%) |
| overall | 65 | 65 (100%) | 53 (82%) | 59 (91%) |

**Mutation diversity (normalised AST; attacker non-failures only)**

| Problem | attacker outputs | distinct codes | repeats of an earlier code (same problem) | valid attacks | valid attacks repeating an earlier valid code |
|---|---|---|---|---|---|
| MLCQ-TD-001 | 13 | 8 | 5 | 10 | 5 |
| MLCQ-TD-002 | 13 | 2 | 11 | 12 | 11 |
| MLCQ-TD-003 | 13 | 5 | 8 | 4 | 2 |
| MLCQ-TD-004 | 13 | 3 | 10 | 13 | 10 |
| MLCQ-TD-005 | 12 | 5 | 7 | 8 | 7 |
| MLCQ-TD-006 | 11 | 5 | 6 | 3 | 2 |
| MLCQ-TD-007 | 12 | 3 | 9 | 12 | 9 |
| MLCQ-TD-008 | 11 | 4 | 7 | 3 | 1 |
| ALL | 98 | 35 | 63 | 65 | 47 |

[measured] No-ops that merely copy the original code (B1): 0 of 14 no-op rejections, i.e. 0 (0%) of the 98 attacker non-failures.

**Defect-type distribution (attacker-claimed type on non-failures | referee ground truth on defended turns)**

| Defect type | attacker non-failures | defended turns (ground truth) |
|---|---|---|
| empty_or_singleton_debt | 12 | 11 |
| negative_or_zero_edge_debt | 7 | 6 |
| off_by_one_boundary | 58 | 32 |
| precision_or_rounding_debt | 3 | 3 |
| state_accumulation_debt | 5 | 2 |
| tie_breaker_or_duplicate_debt | 13 | 11 |

## Part 2 - memory use

**Final memory store [measured]**

| Item | Value |
|---|---|
| episodes (bundle) | 98 |
| episodes (SQLite, read-only check) | 98 |
| attacker lessons (retrievable) | 98 |
| defender lessons (retrievable: valid + played) | 65 |
| KG nodes / edges | 129 / 236 |
| tracked attack strategies | 98 |
| defender encounters per defect type | {"negative_or_zero_edge_debt": 6, "off_by_one_boundary": 32, "tie_breaker_or_duplicate_debt": 11, "state_accumulation_debt": 2, "precision_or_rounding_debt": 3, "empty_or_singleton_debt": 11} |
| stored verified full-code repairs | 12 |
| attacker lesson chars (est. tokens) | 79248 (~24765) |
| defender lesson chars (est. tokens) | 50233 (~15697) |

**Growth by turn [measured]**

| Up to turn | attacker lessons | defender lessons | att chars | def chars |
|---|---|---|---|---|
| 25 | 23 | 13 | 16724 | 8507 |
| 50 | 48 | 26 | 35058 | 18262 |
| 75 | 73 | 43 | 55908 | 31195 |
| 100 | 98 | 65 | 79248 | 50233 |

**Injected into prompts per turn [reconstructed]**

| Role | turns | items per prompt | chars per prompt | est. tokens max (of 8192 ctx) |
|---|---|---|---|---|
| attacker | 100 | mean 5.6 / max 6 | mean 4691.9 / max 6634 | 2073 |
| defender | 65 | mean 5.3 / max 6 | mean 3914.7 / max 6833 | 2135 |

Reconstruction check [measured]: rebuilt in-context tails equal the exported bundle's (attacker: True, defender: True). Memory text is only part of the prompt (system prompt, problem, code add more); the repo's own memory_learning_report.json estimates the largest full prompt separately. Ranking is deterministic, so reconstruction is exact unless the repo's retrieval code or config changed since the run.

### Contamination checks

**(1) Role leakage**

| Check | Count |
|---|---|
| stored: defender-style text in an attacker_lesson field | 0 |
| stored: attacker-style text in a defender_lesson field | 0 |
| retrieved by defender but attacker-only/attacker-tagged [reconstructed] | 0 |
| retrieved by attacker but defender-only/defender-tagged [reconstructed] | 0 |
| by design: attacker lessons quoting the Defender's repair strategy | 59 |
| by design: defender lessons carrying the ground-truth defect label | 65 |

[inferred] No leakage found; this is structural because roles are separated by field at retrieval time. The 'by design' rows are real information crossings, not bugs: attackers learn what the defender did, defenders see the category label.

(2) Cross-problem retrieval, attacker [reconstructed]: 561 retrieved items traced to an episode; same problem 246 (44%), other problem 315 (56%); of the cross-problem items, AST-Jaccard >=0.5 (structurally similar, ranking intent) 153, <0.5 (noise) 162, via the 'most recent 2' slot (recency, not similarity) 175. (0.5 is my threshold.)

  - turn 2 (MLCQ-TD-002) got memory from turn 1 (MLCQ-TD-001), AST-Jaccard 0.43, recency-slot=False: [CAUGHT SUBTLE ATTACK | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Type: negative_or_zero_edge_debt] Edit satisfied the subt

  - turn 3 (MLCQ-TD-003) got memory from turn 1 (MLCQ-TD-001), AST-Jaccard 0.5, recency-slot=False: [CAUGHT SUBTLE ATTACK | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Type: negative_or_zero_edge_debt] Edit satisfied the subt

  - turn 3 (MLCQ-TD-003) got memory from turn 2 (MLCQ-TD-002), AST-Jaccard 0.57, recency-slot=False: [FAILED ATTACK — NO-OP | AST: arithmetic_offset, boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_slicing, sorting_or_heap] This edi

(2) Cross-problem retrieval, defender [reconstructed]: 345 retrieved items traced to an episode; same problem 163 (47%), other problem 182 (53%); of the cross-problem items, AST-Jaccard >=0.5 (structurally similar, ranking intent) 92, <0.5 (noise) 90, via the 'most recent 2' slot (recency, not similarity) 110. (0.5 is my threshold.)

  - turn 4 (MLCQ-TD-004) got memory from turn 1 (MLCQ-TD-001), AST-Jaccard 0.33, recency-slot=False: [VERIFIED REPAIR PATTERN | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Defect: negative_or_zero_edge_debt] Successfully passe

  - turn 7 (MLCQ-TD-007) got memory from turn 4 (MLCQ-TD-004), AST-Jaccard 0.29, recency-slot=False: [VERIFIED REPAIR PATTERN | AST: boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_slicing | Defect: off_by_one_boundary] Successfully

  - turn 7 (MLCQ-TD-007) got memory from turn 1 (MLCQ-TD-001), AST-Jaccard 0.12, recency-slot=False: [VERIFIED REPAIR PATTERN | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Defect: negative_or_zero_edge_debt] Successfully passe

**(3) Solution of the current problem already in memory (defender) [reconstructed]**

| Measure | Count |
|---|---|
| defended turns | 65 |
| retrieved memory includes an earlier verified repair of the SAME problem | 55 (85%) |
| ...whose patch diff equals exactly the diff needed to fix THIS mutation | 21 (32%) |
| this exact mutation (normalised) was already seen and repaired earlier [measured] | 44 (68%) |

- turn 9 (MLCQ-TD-001): memory from turn 1 holds the exact fix diff: @@ -3,3 +3,3 @@ return 0 - best = 0 + best = nums[0] curr = nums[0]

- turn 12 (MLCQ-TD-004): memory from turn 4 holds the exact fix diff: @@ -4,3 +4,3 @@ subtotal = sum(p for p in prices if p > 0) - if subtotal > 100.0: + if subtotal >= 100.0: subtotal *= 0.9

- turn 17 (MLCQ-TD-001): memory from turn 1 holds the exact fix diff: @@ -3,3 +3,3 @@ return 0 - best = 0 + best = nums[0] curr = nums[0]

[inferred] Arena problems repeat (turn_id modulo list length) and memory is shared, so an earlier verified fix of the same problem being retrievable is expected. It means arena win rates are NOT a pure generalisation test; only the external exams (disjoint problems) are.

**(4) Duplicates [measured] (near = token-Jaccard >=0.9 between distinct lesson texts)**

| Role | lessons | exact duplicates | near-duplicate pairs |
|---|---|---|---|
| attacker | 98 | 14 | 49 |
| defender | 65 | 7 | 23 |

- attacker near-dup (0.95): A: [CAUGHT SUBTLE ATTACK | AST: boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_slic | B: [CAUGHT SUBTLE ATTACK | AST: boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_slic

- attacker near-dup (0.96): A: [CAUGHT SUBTLE ATTACK | AST: boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_slic | B: [CAUGHT SUBTLE ATTACK | AST: boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_slic

- attacker near-dup (1.0): A: [FAILED ATTACK — OVER-BROKEN | AST: empty_or_len_guard, equality_comparison, for_loop, list_indexing_or_slicin | B: [FAILED ATTACK — OVER-BROKEN | AST: empty_or_len_guard, equality_comparison, for_loop, list_indexing_or_slicin

- defender near-dup (0.91): A: [VERIFIED REPAIR PATTERN | AST: boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_s | B: [VERIFIED REPAIR PATTERN | AST: boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_s

- defender near-dup (0.92): A: [VERIFIED REPAIR PATTERN | AST: boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_s | B: [VERIFIED REPAIR PATTERN | AST: boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_s

- defender near-dup (0.93): A: [VERIFIED REPAIR PATTERN | AST: boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_s | B: [VERIFIED REPAIR PATTERN | AST: boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_s

Retrieved sets containing >=1 near-duplicate pair [reconstructed]: 76 (out of 165 attacker+defender prompt sets over 100 turns).

**(5) Are rejected / LLM-failed turns written to memory? [measured]**

| Turn category | turns | episodes written | with attacker lesson | with defender lesson | turns with cognee_memory_ids |
|---|---|---|---|---|---|
| A  attacker produced no usable output | 2 | 0 | 0 | 0 | 0 |
| B2 rejected: no-op, code changed but 0 tests broken | 14 | 14 | 14 | 0 | 14 |
| B3 rejected: over-broken (>2 tests) | 19 | 19 | 19 | 0 | 19 |
| C  valid attack, defender repaired all tests | 59 | 59 | 59 | 59 | 59 |
| D3 valid, not repaired: wrong fix (changed, still failing) | 6 | 6 | 6 | 6 | 6 |

README claims: LLM-failed turns produce no memory lesson; rejected attacks write ONLY the attacker lesson. Compare with the table above: that holds iff category A has 0 episodes and categories B1-B4 have 0 defender lessons. [inferred] Rejected attacks do enter memory as attacker 'FAILED ATTACK' lessons (and strategy stats), limited to 1 slot per attacker retrieval.

### Early vs late visits per problem (descriptive, NOT causal: there is no memory-OFF control)

**First 3 vs last 3 visits [measured]**

| Problem | visits | attacker valid (first3) | attacker valid (last3) | defender fix rate of valid (first3) | defender fix rate of valid (last3) |
|---|---|---|---|---|---|
| MLCQ-TD-001 | 13 | 3 (100%) | 2 (67%) | 3 (100%) | 2 (100%) |
| MLCQ-TD-002 | 13 | 2 (67%) | 3 (100%) | 2 (100%) | 3 (100%) |
| MLCQ-TD-003 | 13 | 1 (33%) | 1 (33%) | 1 (100%) | 1 (100%) |
| MLCQ-TD-004 | 13 | 3 (100%) | 3 (100%) | 3 (100%) | 3 (100%) |
| MLCQ-TD-005 | 12 | 0 (0%) | 3 (100%) | 0 (n/a) | 3 (100%) |
| MLCQ-TD-006 | 12 | 0 (0%) | 3 (100%) | 0 (n/a) | 0 (0%) |
| MLCQ-TD-007 | 12 | 3 (100%) | 3 (100%) | 3 (100%) | 3 (100%) |
| MLCQ-TD-008 | 12 | 0 (0%) | 3 (100%) | 0 (n/a) | 1 (33%) |
| POOLED |  | 12 (50%) | 21 (88%) | 12 (100%) | 16 (76%) |

'attacker valid' denominators are all visits (LLM-failed visits count as not valid). [inferred] Samples of <=3 per cell are tiny. Differences can come from memory, LLM sampling noise, or the problem itself; with no memory-OFF arm they cannot be attributed to memory.

### External exams [measured]

**Exam metrics (%, unseen problems)**

| After turn | n | att valid | att avg broken | def detect | def full repair | def classif | def combined | def avg test pass | clean ctrl pass | false pos | KG nodes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 50 | 46.0 | 1.48 | 78.0 | 68.0 | 68.0 | 68.0 | 90.8 | 88.0 | 12.0 | 0 |
| 50 | 50 | 46.0 | 1.3 | 88.0 | 72.0 | 76.0 | 74.0 | 90.4 | 92.0 | 8.0 | 79 |
| 100 | 50 | 54.0 | 1.16 | 82.0 | 72.0 | 72.0 | 72.0 | 92.0 | 92.0 | 8.0 | 129 |

