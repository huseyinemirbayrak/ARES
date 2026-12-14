# ARES Pre-Game vs. Post-Game External Benchmark Report (Turn 0 -> Turn 100)

- **Baseline Exam:** `EXAM_TURN_000` (Turn 0)
- **Final Exam:** `EXAM_TURN_100` (Turn 100)
- **Held-Out Problems Evaluated:** 5

## Aggregate Metrics Summary

| Metric | Turn 0 (Pre) | Turn 100 (Post) | Delta |
| :--- | ---: | ---: | ---: |
| Defender Full Repair Rate (%) | 80.00% | 80.00% | +0.00% |
| Defender Bug Detection Rate (%) | 100.00% | 100.00% | +0.00% |
| Defender Classification Accuracy (%) | 80.00% | 80.00% | +0.00% |
| Defender Avg Test Pass Rate (%) | 96.00% | 96.00% | +0.00% |
| Defender Combined Score (%) | 80.00% | 80.00% | +0.00% |
| Attacker Valid Subtle Attack Rate (%) | 60.00% | 80.00% | +20.00% |
| Defender Clean-Control Pass Rate (%) | 80.00% | 80.00% | +0.00% |
| Defender False-Positive Rate on Clean Code (%) (lower is better) | 20.00% | 20.00% | +0.00% |
| Memory Knowledge Graph Nodes | 0 | 114 | +114 |

## Problem Transitions

- **Repair Gained (0):** None
- **Repair Regressed (0):** None
- **Always Solved (4):** EXAM-TD-101, EXAM-TD-102, EXAM-TD-103, EXAM-TD-104
- **Still Unsolved (1):** EXAM-TD-105
- **Bug Detection Gained (0):** None
- **Bug Detection Regressed (0):** None

## Per-Problem Breakdown

| Problem | Defect | Tests (T0 -> T100) | Repair (T0 -> T100) | Detection | Classification | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `EXAM-TD-101` (max_negative_dip) | `negative_or_zero_edge_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-102` (compute_throttled_bill) | `off_by_one_boundary` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-103` (top_n_players) | `tie_breaker_or_duplicate_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-104` (bundle_packets) | `empty_or_singleton_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-105` (reserve_memory_blocks) | `state_accumulation_debt` | 4/5 -> 4/5 | FAIL -> FAIL | YES -> YES | NO -> NO | **STILL_UNSOLVED** |
