# Attacker empty-response diagnostics

Calls recorded: 90

## Per variant (all problems)

| Group | calls | empty | JSON parses | non-empty mutated_code | HTTP/timeout errors | mean eval_count | mean wall s | done_reason | thinking text returned | empty but thinking present |
|---|---|---|---|---|---|---|---|---|---|---|
| A baseline | 15 | 0/15 | 10/15 | 10/15 | 0 | 511 | 9.5 | {"stop": 10, "length": 5} | 0/15 | 0 |
| B format_off | 15 | 0/15 | 11/15 | 11/15 | 0 | 471 | 8.0 | {"stop": 11, "length": 4} | 0/15 | 0 |
| C think_default | 15 | 15/15 | 0/15 | 0/15 | 0 | 774 | 12.8 | {"length": 15} | 15/15 | 15 |
| D bigger_num_predict | 15 | 0/15 | 13/15 | 13/15 | 2 | 684 | 71.8 | {"stop": 13} | 0/15 | 0 |
| E format_off+bigger_num_predict | 15 | 0/15 | 11/15 | 11/15 | 3 | 449 | 425.7 | {"stop": 12} | 0/15 | 0 |
| F num_ctx_16384 | 15 | 0/15 | 12/15 | 12/15 | 0 | 453 | 13.5 | {"stop": 12, "length": 3} | 0/15 | 0 |

## Per variant and problem

| Group | calls | empty | JSON parses | non-empty mutated_code | HTTP/timeout errors | mean eval_count | mean wall s | done_reason | thinking text returned | empty but thinking present |
|---|---|---|---|---|---|---|---|---|---|---|
| A baseline / MLCQ-TD-001 | 5 | 0/5 | 5/5 | 5/5 | 0 | 304 | 6.3 | {"stop": 5} | 0/5 | 0 |
| A baseline / MLCQ-TD-003 | 5 | 0/5 | 2/5 | 2/5 | 0 | 619 | 11.1 | {"stop": 2, "length": 3} | 0/5 | 0 |
| A baseline / MLCQ-TD-006 | 5 | 0/5 | 3/5 | 3/5 | 0 | 610 | 11.1 | {"stop": 3, "length": 2} | 0/5 | 0 |
| B format_off / MLCQ-TD-001 | 5 | 0/5 | 5/5 | 5/5 | 0 | 302 | 5.0 | {"stop": 5} | 0/5 | 0 |
| B format_off / MLCQ-TD-003 | 5 | 0/5 | 4/5 | 4/5 | 0 | 453 | 7.4 | {"stop": 4, "length": 1} | 0/5 | 0 |
| B format_off / MLCQ-TD-006 | 5 | 0/5 | 2/5 | 2/5 | 0 | 658 | 11.6 | {"length": 3, "stop": 2} | 0/5 | 0 |
| C think_default / MLCQ-TD-001 | 5 | 5/5 | 0/5 | 0/5 | 0 | 768 | 12.9 | {"length": 5} | 5/5 | 5 |
| C think_default / MLCQ-TD-003 | 5 | 5/5 | 0/5 | 0/5 | 0 | 786 | 12.9 | {"length": 5} | 5/5 | 5 |
| C think_default / MLCQ-TD-006 | 5 | 5/5 | 0/5 | 0/5 | 0 | 768 | 12.7 | {"length": 5} | 5/5 | 5 |
| D bigger_num_predict / MLCQ-TD-001 | 5 | 0/5 | 5/5 | 5/5 | 0 | 298 | 5.1 | {"stop": 5} | 0/5 | 0 |
| D bigger_num_predict / MLCQ-TD-003 | 5 | 0/5 | 4/5 | 4/5 | 1 | 891 | 24.8 | {"stop": 4} | 0/5 | 0 |
| D bigger_num_predict / MLCQ-TD-006 | 5 | 0/5 | 4/5 | 4/5 | 1 | 959 | 185.6 | {"stop": 4} | 0/5 | 0 |
| E format_off+bigger_num_predict / MLCQ-TD-001 | 5 | 0/5 | 5/5 | 5/5 | 0 | 299 | 1215.6 | {"stop": 5} | 0/5 | 0 |
| E format_off+bigger_num_predict / MLCQ-TD-003 | 5 | 0/5 | 3/5 | 3/5 | 2 | 375 | 32.6 | {"stop": 3} | 0/5 | 0 |
| E format_off+bigger_num_predict / MLCQ-TD-006 | 5 | 0/5 | 3/5 | 3/5 | 1 | 690 | 28.9 | {"stop": 4} | 0/5 | 0 |
| F num_ctx_16384 / MLCQ-TD-001 | 5 | 0/5 | 5/5 | 5/5 | 0 | 298 | 8.9 | {"stop": 5} | 0/5 | 0 |
| F num_ctx_16384 / MLCQ-TD-003 | 5 | 0/5 | 4/5 | 4/5 | 0 | 485 | 14.3 | {"stop": 4, "length": 1} | 0/5 | 0 |
| F num_ctx_16384 / MLCQ-TD-006 | 5 | 0/5 | 3/5 | 3/5 | 0 | 578 | 17.3 | {"length": 2, "stop": 3} | 0/5 | 0 |

## What the data suggests (numbers only)

- Variant B (format_off): empty 0/15 vs baseline 0/15; usable mutated_code 11/15 vs 10/15. Fisher p=1.000: NOT statistically meaningful at this sample size.
- Variant C (think_default): empty 15/15 vs baseline 0/15; usable mutated_code 0/15 vs 10/15. Fisher p=0.000: statistically distinguishable at p<0.05 (Fisher exact).
- Variant D (bigger_num_predict): empty 0/15 vs baseline 0/15; usable mutated_code 13/15 vs 10/15. Fisher p=1.000: NOT statistically meaningful at this sample size.
- Variant E (format_off+bigger_num_predict): empty 0/15 vs baseline 0/15; usable mutated_code 11/15 vs 10/15. Fisher p=1.000: NOT statistically meaningful at this sample size.
- Variant F (num_ctx_16384): empty 0/15 vs baseline 0/15; usable mutated_code 12/15 vs 10/15. Fisher p=1.000: NOT statistically meaningful at this sample size.
- Overall 15/90 calls returned empty content; of these 15 carried thinking text and 15 stopped with done_reason=length.
- Baseline empty rate by problem: MLCQ-TD-006 0%, MLCQ-TD-003 0%, MLCQ-TD-001 0%.
- Caveat: cells hold only a handful of calls each (typically 5). Per-problem and per-variant differences of 1-2 calls are within sampling noise; only treat a difference as real where the Fisher line above says so, and treat even those as hypotheses (variants were run sequentially, not interleaved, so server state/thermal drift is confounded).
