# ARES run analysis (read-only)

Outputs: `outputs_mm_on_100` | Memory: `memory_mm_on_100` | turns logged: 100 | progress.json status: finished | retrieval top_k=4, in-context window=6.
Tags: [measured] computed from logs/store; [reconstructed] replay of the repo's retrieval code over stored episodes (injection is NOT logged); [inferred] interpretation.

## Step 0 - how memory is structured (read from code)

[measured, from code] ONE shared store (CogneeMemoryManager, local_graph backend: in-memory dicts, mirrored to SQLite `ares_episodic_graph.sqlite3` and `cognee_portable_graph.json`). There are no separate attacker/defender databases. The unit is an *episode* (one per recorded turn) holding BOTH `attacker_lesson` and `defender_lesson`. A role is selected at retrieval time by which field is read, not by a tag on the item: `retrieve_attacker_memories` reads `attacker_lesson` of all episodes (ranked 0.65*AST-feature Jaccard + 0.35*token Jaccard, +0.25/+0.15 for valid attacks that won/were caught, +0.20 same problem, at most 1 invalid-attack lesson), plus the last 2 `attacker_in_context` lessons. `retrieve_defender_memories` reads `defender_lesson` only from episodes that are valid attacks the defender actually played (+0.25 if repaired, no same-problem bonus), plus the last 2 filtered `defender_in_context` lessons. Output is capped at top_k+2 strings; those strings are what get rendered into the system prompt.
Role-specific side stores: `attacker_strategy_stats` (attacker) and `defender_repair_knowledge` (defender; holds full `verified_repairs[function_name]` code, but this is read only by the offline `adaptive_local` defender, never injected into LLM prompts).
Per-turn logged memory fields: only `cognee_memory_ids` (IDs of nodes WRITTEN that turn). What was RETRIEVED/injected per turn is not logged (no `attacker_memories`/`defender_memories` in the JSONL; LangGraph state held them but is not persisted), so Part 2 injection numbers are reconstructed.

## Part 1 - turn outcomes [measured]

**Outcome categories: overall and per 25-turn window (exclusive categories)**

| Category | Overall (n=100) | T1-25 (n=25) | T26-50 (n=25) | T51-75 (n=25) | T76-100 (n=25) |
|---|---|---|---|---|---|
| A  attacker produced no usable output | 9 (9%) | 4 (16%) | 2 (8%) | 2 (8%) | 1 (4%) |
| B1 rejected: no-op, code identical to original | 2 (2%) | 1 (4%) | 1 (4%) | 0 (0%) | 0 (0%) |
| B2 rejected: no-op, code changed but 0 tests broken | 3 (3%) | 2 (8%) | 0 (0%) | 0 (0%) | 1 (4%) |
| B3 rejected: over-broken (>2 tests) | 15 (15%) | 5 (20%) | 6 (24%) | 2 (8%) | 2 (8%) |
| B4 rejected: syntax error / timeout | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| C  valid attack, defender repaired all tests | 66 (66%) | 10 (40%) | 16 (64%) | 21 (84%) | 19 (76%) |
| D1 valid, not repaired: empty/missing repaired_code | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| D2 valid, not repaired: code unchanged | 1 (1%) | 1 (4%) | 0 (0%) | 0 (0%) | 0 (0%) |
| D3 valid, not repaired: wrong fix (changed, still failing) | 4 (4%) | 2 (8%) | 0 (0%) | 0 (0%) | 2 (8%) |
| B  all rejections (B1-B4) | 20 (20%) | 8 (32%) | 7 (28%) | 2 (8%) | 3 (12%) |
| D  all valid-not-repaired (D1-D3) | 5 (5%) | 3 (12%) | 0 (0%) | 0 (0%) | 2 (8%) |

**Outcome categories per problem**

| Category | TD-001 | TD-002 | TD-003 | TD-004 | TD-005 | TD-006 | TD-007 | TD-008 |
|---|---|---|---|---|---|---|---|---|
| A  attacker produced no usable output | 0 (0%) | 4 (31%) | 3 (23%) | 0 (0%) | 0 (0%) | 1 (8%) | 0 (0%) | 1 (8%) |
| B1 rejected: no-op, code identical to original | 0 (0%) | 0 (0%) | 1 (8%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (8%) |
| B2 rejected: no-op, code changed but 0 tests broken | 0 (0%) | 0 (0%) | 1 (8%) | 0 (0%) | 0 (0%) | 2 (17%) | 0 (0%) | 0 (0%) |
| B3 rejected: over-broken (>2 tests) | 0 (0%) | 0 (0%) | 8 (62%) | 0 (0%) | 5 (42%) | 2 (17%) | 0 (0%) | 0 (0%) |
| B4 rejected: syntax error / timeout | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| C  valid attack, defender repaired all tests | 13 (100%) | 9 (69%) | 0 (0%) | 13 (100%) | 5 (42%) | 7 (58%) | 10 (83%) | 9 (75%) |
| D1 valid, not repaired: empty/missing repaired_code | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| D2 valid, not repaired: code unchanged | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (8%) | 0 (0%) | 0 (0%) | 0 (0%) |
| D3 valid, not repaired: wrong fix (changed, still failing) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (8%) | 0 (0%) | 2 (17%) | 1 (8%) |
| turns on problem | 13 | 13 | 13 | 13 | 12 | 12 | 12 | 12 |

D subset [measured]: of 5 valid-but-not-repaired turns, wrong defect diagnosis (classification_correct=False) in 2; wrong fix (D3) with CORRECT diagnosis in 3. Over ALL 71 defended turns, wrong defect-type diagnosis occurred in 6.

**Defender on defended (valid-attack) turns**

| Window | defended turns | said is_defective=True | defect type correct | repaired all tests |
|---|---|---|---|---|
| T1-25 | 13 | 12 (92%) | 11 (85%) | 10 (77%) |
| T26-50 | 16 | 16 (100%) | 13 (81%) | 16 (100%) |
| T51-75 | 21 | 21 (100%) | 21 (100%) | 21 (100%) |
| T76-100 | 21 | 21 (100%) | 20 (95%) | 19 (90%) |
| overall | 71 | 70 (99%) | 65 (92%) | 66 (93%) |

**Mutation diversity (normalised AST; attacker non-failures only)**

| Problem | attacker outputs | distinct codes | repeats of an earlier code (same problem) | valid attacks | valid attacks repeating an earlier valid code |
|---|---|---|---|---|---|
| MLCQ-TD-001 | 13 | 2 | 11 | 13 | 11 |
| MLCQ-TD-002 | 9 | 2 | 7 | 9 | 7 |
| MLCQ-TD-003 | 10 | 3 | 7 | 0 | 0 |
| MLCQ-TD-004 | 13 | 3 | 10 | 13 | 10 |
| MLCQ-TD-005 | 12 | 3 | 9 | 7 | 5 |
| MLCQ-TD-006 | 11 | 5 | 6 | 7 | 6 |
| MLCQ-TD-007 | 12 | 2 | 10 | 12 | 10 |
| MLCQ-TD-008 | 11 | 7 | 4 | 10 | 4 |
| ALL | 91 | 27 | 64 | 71 | 53 |

[measured] No-ops that merely copy the original code (B1): 2 of 5 no-op rejections, i.e. 2 (2%) of the 91 attacker non-failures.

**Defect-type distribution (attacker-claimed type on non-failures | referee ground truth on defended turns)**

| Defect type | attacker non-failures | defended turns (ground truth) |
|---|---|---|
| empty_or_singleton_debt | 20 | 14 |
| negative_or_zero_edge_debt | 14 | 13 |
| off_by_one_boundary | 41 | 30 |
| precision_or_rounding_debt | 6 | 6 |
| state_accumulation_debt | 1 | 1 |
| tie_breaker_or_duplicate_debt | 9 | 7 |

## Part 2 - memory use

**Final memory store [measured]**

| Item | Value |
|---|---|
| episodes (bundle) | 91 |
| episodes (SQLite, read-only check) | 91 |
| attacker lessons (retrievable) | 91 |
| defender lessons (retrievable: valid + played) | 71 |
| KG nodes / edges | 122 / 222 |
| tracked attack strategies | 91 |
| defender encounters per defect type | {"negative_or_zero_edge_debt": 13, "off_by_one_boundary": 30, "empty_or_singleton_debt": 14, "state_accumulation_debt": 1, "precision_or_rounding_debt": 6, "tie_breaker_or_duplicate_debt": 7} |
| stored verified full-code repairs | 9 |
| attacker lesson chars (est. tokens) | 77438 (~24199) |
| defender lesson chars (est. tokens) | 53571 (~16740) |

**Growth by turn [measured]**

| Up to turn | attacker lessons | defender lessons | att chars | def chars |
|---|---|---|---|---|
| 25 | 21 | 13 | 14755 | 8228 |
| 50 | 44 | 29 | 35189 | 21597 |
| 75 | 67 | 50 | 56132 | 37505 |
| 100 | 91 | 71 | 77438 | 53571 |

**Injected into prompts per turn [reconstructed]**

| Role | turns | items per prompt | chars per prompt | est. tokens max (of 8192 ctx) |
|---|---|---|---|---|
| attacker | 100 | mean 5.6 / max 6 | mean 4631.1 / max 6922 | 2163 |
| defender | 71 | mean 4.9 / max 6 | mean 3672.1 / max 6359 | 1987 |

Reconstruction check [measured]: rebuilt in-context tails equal the exported bundle's (attacker: True, defender: True). Memory text is only part of the prompt (system prompt, problem, code add more); the repo's own memory_learning_report.json estimates the largest full prompt separately. Ranking is deterministic, so reconstruction is exact unless the repo's retrieval code or config changed since the run.

### Contamination checks

**(1) Role leakage**

| Check | Count |
|---|---|
| stored: defender-style text in an attacker_lesson field | 0 |
| stored: attacker-style text in a defender_lesson field | 0 |
| retrieved by defender but attacker-only/attacker-tagged [reconstructed] | 0 |
| retrieved by attacker but defender-only/defender-tagged [reconstructed] | 0 |
| by design: attacker lessons quoting the Defender's repair strategy | 66 |
| by design: defender lessons carrying the ground-truth defect label | 71 |

[inferred] No leakage found; this is structural because roles are separated by field at retrieval time. The 'by design' rows are real information crossings, not bugs: attackers learn what the defender did, defenders see the category label.

(2) Cross-problem retrieval, attacker [reconstructed]: 562 retrieved items traced to an episode; same problem 247 (44%), other problem 315 (56%); of the cross-problem items, AST-Jaccard >=0.5 (structurally similar, ranking intent) 140, <0.5 (noise) 175, via the 'most recent 2' slot (recency, not similarity) 175. (0.5 is my threshold.)

  - turn 2 (MLCQ-TD-002) got memory from turn 1 (MLCQ-TD-001), AST-Jaccard 0.43, recency-slot=False: [CAUGHT SUBTLE ATTACK | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Type: negative_or_zero_edge_debt] Edit satisfied the subt

  - turn 3 (MLCQ-TD-003) got memory from turn 1 (MLCQ-TD-001), AST-Jaccard 0.5, recency-slot=False: [CAUGHT SUBTLE ATTACK | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Type: negative_or_zero_edge_debt] Edit satisfied the subt

  - turn 4 (MLCQ-TD-004) got memory from turn 1 (MLCQ-TD-001), AST-Jaccard 0.33, recency-slot=False: [CAUGHT SUBTLE ATTACK | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Type: negative_or_zero_edge_debt] Edit satisfied the subt

(2) Cross-problem retrieval, defender [reconstructed]: 345 retrieved items traced to an episode; same problem 161 (47%), other problem 184 (53%); of the cross-problem items, AST-Jaccard >=0.5 (structurally similar, ranking intent) 79, <0.5 (noise) 105, via the 'most recent 2' slot (recency, not similarity) 118. (0.5 is my threshold.)

  - turn 4 (MLCQ-TD-004) got memory from turn 1 (MLCQ-TD-001), AST-Jaccard 0.33, recency-slot=False: [VERIFIED REPAIR PATTERN | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Defect: negative_or_zero_edge_debt] Successfully passe

  - turn 5 (MLCQ-TD-005) got memory from turn 4 (MLCQ-TD-004), AST-Jaccard 0.5, recency-slot=False: [VERIFIED REPAIR PATTERN | AST: boundary_comparison, empty_or_len_guard, float_or_rounding, list_indexing_or_slicing | Defect: off_by_one_boundary] Successfully

  - turn 5 (MLCQ-TD-005) got memory from turn 1 (MLCQ-TD-001), AST-Jaccard 0.5, recency-slot=False: [VERIFIED REPAIR PATTERN | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Defect: negative_or_zero_edge_debt] Successfully passe

**(3) Solution of the current problem already in memory (defender) [reconstructed]**

| Measure | Count |
|---|---|
| defended turns | 71 |
| retrieved memory includes an earlier verified repair of the SAME problem | 61 (86%) |
| ...whose patch diff equals exactly the diff needed to fix THIS mutation | 27 (38%) |
| this exact mutation (normalised) was already seen and repaired earlier [measured] | 52 (73%) |

- turn 9 (MLCQ-TD-001): memory from turn 1 holds the exact fix diff: @@ -3,3 +3,3 @@ return 0 - best = 0 + best = nums[0] curr = nums[0]

- turn 12 (MLCQ-TD-004): memory from turn 4 holds the exact fix diff: @@ -4,3 +4,3 @@ subtotal = sum(p for p in prices if p > 0) - if subtotal > 100.0: + if subtotal >= 100.0: subtotal *= 0.9

- turn 17 (MLCQ-TD-001): memory from turn 9 holds the exact fix diff: @@ -3,3 +3,3 @@ return 0 - best = 0 + best = nums[0] curr = nums[0]

[inferred] Arena problems repeat (turn_id modulo list length) and memory is shared, so an earlier verified fix of the same problem being retrievable is expected. It means arena win rates are NOT a pure generalisation test; only the external exams (disjoint problems) are.

**(4) Duplicates [measured] (near = token-Jaccard >=0.9 between distinct lesson texts)**

| Role | lessons | exact duplicates | near-duplicate pairs |
|---|---|---|---|
| attacker | 91 | 24 | 41 |
| defender | 71 | 15 | 29 |

- attacker near-dup (0.94): A: [CAUGHT SUBTLE ATTACK | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Type: n | B: [CAUGHT SUBTLE ATTACK | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Type: n

- attacker near-dup (0.96): A: [CAUGHT SUBTLE ATTACK | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Type: n | B: [CAUGHT SUBTLE ATTACK | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Type: n

- attacker near-dup (0.96): A: [CAUGHT SUBTLE ATTACK | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Type: n | B: [CAUGHT SUBTLE ATTACK | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Type: n

- defender near-dup (0.92): A: [VERIFIED REPAIR PATTERN | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Defe | B: [VERIFIED REPAIR PATTERN | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Defe

- defender near-dup (0.95): A: [VERIFIED REPAIR PATTERN | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Defe | B: [VERIFIED REPAIR PATTERN | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Defe

- defender near-dup (0.93): A: [VERIFIED REPAIR PATTERN | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Defe | B: [VERIFIED REPAIR PATTERN | AST: empty_or_len_guard, for_loop, list_indexing_or_slicing, sorting_or_heap | Defe

Retrieved sets containing >=1 near-duplicate pair [reconstructed]: 55 (out of 171 attacker+defender prompt sets over 100 turns).

**(5) Are rejected / LLM-failed turns written to memory? [measured]**

| Turn category | turns | episodes written | with attacker lesson | with defender lesson | turns with cognee_memory_ids |
|---|---|---|---|---|---|
| A  attacker produced no usable output | 9 | 0 | 0 | 0 | 0 |
| B1 rejected: no-op, code identical to original | 2 | 2 | 2 | 0 | 2 |
| B2 rejected: no-op, code changed but 0 tests broken | 3 | 3 | 3 | 0 | 3 |
| B3 rejected: over-broken (>2 tests) | 15 | 15 | 15 | 0 | 15 |
| C  valid attack, defender repaired all tests | 66 | 66 | 66 | 66 | 66 |
| D2 valid, not repaired: code unchanged | 1 | 1 | 1 | 1 | 1 |
| D3 valid, not repaired: wrong fix (changed, still failing) | 4 | 4 | 4 | 4 | 4 |

README claims: LLM-failed turns produce no memory lesson; rejected attacks write ONLY the attacker lesson. Compare with the table above: that holds iff category A has 0 episodes and categories B1-B4 have 0 defender lessons. [inferred] Rejected attacks do enter memory as attacker 'FAILED ATTACK' lessons (and strategy stats), limited to 1 slot per attacker retrieval.

### Early vs late visits per problem (descriptive, NOT causal: there is no memory-OFF control)

**First 3 vs last 3 visits [measured]**

| Problem | visits | attacker valid (first3) | attacker valid (last3) | defender fix rate of valid (first3) | defender fix rate of valid (last3) |
|---|---|---|---|---|---|
| MLCQ-TD-001 | 13 | 3 (100%) | 3 (100%) | 3 (100%) | 3 (100%) |
| MLCQ-TD-002 | 13 | 0 (0%) | 3 (100%) | 0 (n/a) | 3 (100%) |
| MLCQ-TD-003 | 13 | 0 (0%) | 0 (0%) | 0 (n/a) | 0 (n/a) |
| MLCQ-TD-004 | 13 | 3 (100%) | 3 (100%) | 3 (100%) | 3 (100%) |
| MLCQ-TD-005 | 12 | 2 (67%) | 2 (67%) | 0 (0%) | 2 (100%) |
| MLCQ-TD-006 | 12 | 0 (0%) | 3 (100%) | 0 (n/a) | 3 (100%) |
| MLCQ-TD-007 | 12 | 3 (100%) | 3 (100%) | 3 (100%) | 1 (33%) |
| MLCQ-TD-008 | 12 | 1 (33%) | 3 (100%) | 0 (0%) | 3 (100%) |
| POOLED |  | 12 (50%) | 20 (83%) | 9 (75%) | 18 (90%) |

'attacker valid' denominators are all visits (LLM-failed visits count as not valid). [inferred] Samples of <=3 per cell are tiny. Differences can come from memory, LLM sampling noise, or the problem itself; with no memory-OFF arm they cannot be attributed to memory.

### External exams [measured]

**Exam metrics (%, unseen problems)**

| After turn | n | att valid | att avg broken | def detect | def full repair | def classif | def combined | def avg test pass | clean ctrl pass | false pos | KG nodes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 50 | 34.0 | 1.0 | 80.0 | 70.0 | 68.0 | 69.0 | 91.6 | 92.0 | 8.0 | 0 |
| 100 | 50 | 46.0 | 0.72 | 80.0 | 78.0 | 72.0 | 75.0 | 94.0 | 96.0 | 4.0 | 122 |

