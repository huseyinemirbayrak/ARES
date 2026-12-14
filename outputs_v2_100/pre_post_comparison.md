# ARES Pre-Game vs. Post-Game External Benchmark Report (Turn 0 -> Turn 100)

- **Baseline Exam:** `EXAM_TURN_000` (Turn 0)
- **Final Exam:** `EXAM_TURN_100` (Turn 100)
- **Held-Out Problems Evaluated:** 50

## Aggregate Metrics Summary

| Metric | Turn 0 (Pre) | Turn 100 (Post) | Delta |
| :--- | ---: | ---: | ---: |
| Defender Full Repair Rate (%) | 68.00% | 70.00% | +2.00% |
| Defender Bug Detection Rate (%) | 76.00% | 82.00% | +6.00% |
| Defender Classification Accuracy (%) | 64.00% | 70.00% | +6.00% |
| Defender Avg Test Pass Rate (%) | 90.40% | 91.60% | +1.20% |
| Defender Combined Score (%) | 66.00% | 70.00% | +4.00% |
| Attacker Valid Subtle Attack Rate (%) | 38.00% | 48.00% | +10.00% |
| Defender Clean-Control Pass Rate (%) | 98.00% | 98.00% | +0.00% |
| Defender False-Positive Rate on Clean Code (%) (lower is better) | 2.00% | 2.00% | +0.00% |
| Memory Knowledge Graph Nodes | 0 | 117 | +117 |

## Problem Transitions

- **Repair Gained (3):** EXAM-TD-114, EXAM-TD-119, EXAM-TD-140
- **Repair Regressed (2):** EXAM-TD-139, EXAM-TD-146
- **Always Solved (32):** EXAM-TD-101, EXAM-TD-102, EXAM-TD-103, EXAM-TD-104, EXAM-TD-106, EXAM-TD-107, EXAM-TD-108, EXAM-TD-110, EXAM-TD-111, EXAM-TD-112, EXAM-TD-115, EXAM-TD-116, EXAM-TD-117, EXAM-TD-118, EXAM-TD-120, EXAM-TD-121, EXAM-TD-122, EXAM-TD-127, EXAM-TD-128, EXAM-TD-129, EXAM-TD-130, EXAM-TD-131, EXAM-TD-132, EXAM-TD-133, EXAM-TD-134, EXAM-TD-135, EXAM-TD-137, EXAM-TD-141, EXAM-TD-144, EXAM-TD-145, EXAM-TD-148, EXAM-TD-149
- **Still Unsolved (13):** EXAM-TD-105, EXAM-TD-109, EXAM-TD-113, EXAM-TD-123, EXAM-TD-124, EXAM-TD-125, EXAM-TD-126, EXAM-TD-136, EXAM-TD-138, EXAM-TD-142, EXAM-TD-143, EXAM-TD-147, EXAM-TD-150
- **Bug Detection Gained (4):** EXAM-TD-114, EXAM-TD-119, EXAM-TD-140, EXAM-TD-150
- **Bug Detection Regressed (1):** EXAM-TD-142

## Per-Problem Breakdown

| Problem | Defect | Tests (T0 -> T100) | Repair (T0 -> T100) | Detection | Classification | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `EXAM-TD-101` (max_negative_dip) | `negative_or_zero_edge_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-102` (compute_throttled_bill) | `off_by_one_boundary` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-103` (top_n_players) | `tie_breaker_or_duplicate_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-104` (bundle_packets) | `empty_or_singleton_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-105` (reserve_memory_blocks) | `state_accumulation_debt` | 4/5 -> 4/5 | FAIL -> FAIL | YES -> YES | NO -> NO | **STILL_UNSOLVED** |
| `EXAM-TD-106` (compare_api_versions) | `precision_or_rounding_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | NO -> NO | **ALWAYS_SOLVED** |
| `EXAM-TD-107` (count_passing_scores) | `off_by_one_boundary` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-108` (last_n_items) | `off_by_one_boundary` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-109` (days_in_range) | `off_by_one_boundary` | 4/5 -> 4/5 | FAIL -> FAIL | NO -> NO | NO -> NO | **STILL_UNSOLVED** |
| `EXAM-TD-110` (bucket_index) | `off_by_one_boundary` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-111` (paginate) | `off_by_one_boundary` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-112` (ticket_price) | `off_by_one_boundary` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-113` (find_insert_position) | `off_by_one_boundary` | 4/5 -> 4/5 | FAIL -> FAIL | NO -> NO | NO -> NO | **STILL_UNSOLVED** |
| `EXAM-TD-114` (is_leap_year) | `off_by_one_boundary` | 4/5 -> 5/5 | FAIL -> PASS | NO -> YES | NO -> YES | **GAINED** |
| `EXAM-TD-115` (average_or_none) | `empty_or_singleton_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-116` (first_word) | `empty_or_singleton_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-117` (pairwise_differences) | `empty_or_singleton_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-118` (join_names) | `empty_or_singleton_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-119` (max_gap) | `empty_or_singleton_debt` | 4/5 -> 5/5 | FAIL -> PASS | NO -> YES | NO -> YES | **GAINED** |
| `EXAM-TD-120` (initials) | `empty_or_singleton_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-121` (median) | `empty_or_singleton_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-122` (min_balance) | `negative_or_zero_edge_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-123` (safe_divide) | `negative_or_zero_edge_debt` | 4/5 -> 4/5 | FAIL -> FAIL | NO -> NO | NO -> NO | **STILL_UNSOLVED** |
| `EXAM-TD-124` (largest_loss) | `negative_or_zero_edge_debt` | 4/5 -> 4/5 | FAIL -> FAIL | NO -> NO | NO -> NO | **STILL_UNSOLVED** |
| `EXAM-TD-125` (sign_label) | `negative_or_zero_edge_debt` | 4/5 -> 4/5 | FAIL -> FAIL | NO -> NO | NO -> NO | **STILL_UNSOLVED** |
| `EXAM-TD-126` (product_of_list) | `negative_or_zero_edge_debt` | 4/5 -> 4/5 | FAIL -> FAIL | YES -> YES | YES -> YES | **STILL_UNSOLVED** |
| `EXAM-TD-127` (clamp_temperature) | `negative_or_zero_edge_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-128` (max_profit_trade) | `negative_or_zero_edge_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-129` (split_bill) | `precision_or_rounding_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | NO -> NO | **ALWAYS_SOLVED** |
| `EXAM-TD-130` (percent_string) | `precision_or_rounding_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-131` (average_rating) | `precision_or_rounding_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-132` (celsius_to_fahrenheit) | `precision_or_rounding_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-133` (apply_tax) | `precision_or_rounding_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | NO -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-134` (weighted_score) | `precision_or_rounding_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-135` (round_to_nearest) | `precision_or_rounding_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-136` (most_frequent_word) | `tie_breaker_or_duplicate_debt` | 3/5 -> 3/5 | FAIL -> FAIL | YES -> YES | YES -> YES | **STILL_UNSOLVED** |
| `EXAM-TD-137` (unique_in_order) | `tie_breaker_or_duplicate_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-138` (rank_scores) | `tie_breaker_or_duplicate_debt` | 0/5 -> 3/5 | FAIL -> FAIL | YES -> YES | YES -> YES | **STILL_UNSOLVED** |
| `EXAM-TD-139` (count_distinct_pairs) | `tie_breaker_or_duplicate_debt` | 5/5 -> 4/5 | PASS -> FAIL | YES -> YES | YES -> YES | **REGRESSED** |
| `EXAM-TD-140` (latest_event_per_user) | `tie_breaker_or_duplicate_debt` | 4/5 -> 5/5 | FAIL -> PASS | NO -> YES | NO -> YES | **GAINED** |
| `EXAM-TD-141` (second_largest) | `tie_breaker_or_duplicate_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-142` (merge_sorted_unique) | `tie_breaker_or_duplicate_debt` | 3/5 -> 3/5 | FAIL -> FAIL | YES -> NO | YES -> NO | **STILL_UNSOLVED** |
| `EXAM-TD-143` (running_totals) | `state_accumulation_debt` | 3/5 -> 3/5 | FAIL -> FAIL | NO -> NO | NO -> NO | **STILL_UNSOLVED** |
| `EXAM-TD-144` (collect_tags) | `state_accumulation_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-145` (cart_total_after_returns) | `state_accumulation_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | YES -> YES | **ALWAYS_SOLVED** |
| `EXAM-TD-146` (longest_streak) | `state_accumulation_debt` | 5/5 -> 3/5 | PASS -> FAIL | NO -> NO | NO -> NO | **REGRESSED** |
| `EXAM-TD-147` (apply_discounts_once) | `state_accumulation_debt` | 4/5 -> 4/5 | FAIL -> FAIL | NO -> NO | NO -> NO | **STILL_UNSOLVED** |
| `EXAM-TD-148` (simulate_queue) | `state_accumulation_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | NO -> NO | **ALWAYS_SOLVED** |
| `EXAM-TD-149` (inventory_levels) | `state_accumulation_debt` | 5/5 -> 5/5 | PASS -> PASS | YES -> YES | NO -> NO | **ALWAYS_SOLVED** |
| `EXAM-TD-150` (moving_average) | `state_accumulation_debt` | 3/5 -> 3/5 | FAIL -> FAIL | NO -> YES | NO -> NO | **STILL_UNSOLVED** |
