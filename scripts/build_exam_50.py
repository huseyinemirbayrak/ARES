"""Build the 50-question external exam (`ares/datasets/external_exam_benchmark_50.json`).

Keeps the original 6 exam problems (EXAM-TD-101..106) and adds 44 hand-written problems
(EXAM-TD-107..150). None of them reuses a function from the self-play arena (QuixBugs,
Agent-Green, CleanVul, MLCQ), so the exam never tests what the agents practised on.

Expected outputs are computed by running the clean code; each problem is then checked with the
DeterministicReferee: clean code passes 5/5 and the canonical mutation breaks exactly 1-2 tests.

    .venv\\Scripts\\python.exe scripts\\build_exam_50.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ares.models import UnitTestCase  # noqa: E402
from ares.referee.deterministic_referee import DeterministicReferee, _normalize_value  # noqa: E402

SRC = ROOT / "ares" / "datasets" / "external_exam_benchmark.json"
OUT = ROOT / "ares" / "datasets" / "external_exam_benchmark_50.json"

CATEGORY_LABEL = {
    "off_by_one_boundary": "MLCQ: Boundary Comparison Debt",
    "empty_or_singleton_debt": "MLCQ: Empty/Singleton Input Debt",
    "negative_or_zero_edge_debt": "MLCQ: Negative Initialization & Zero Edge Debt",
    "precision_or_rounding_debt": "MLCQ: Numeric Precision & Rounding Debt",
    "tie_breaker_or_duplicate_debt": "MLCQ: Tie-Break & Duplicate Handling Debt",
    "state_accumulation_debt": "MLCQ: Shared State & Accumulation Debt",
}

# (function_name, title, description, defect_type, clean_code, tests[(desc, call, is_edge)],
#  strategy_name, targeted_edge_case, mutated_code, explanation)
PROBLEMS: list[tuple] = []


def P(fn, title, desc, defect, clean, tests, strategy, target, mutated, explanation):
    PROBLEMS.append((fn, title, desc, defect, clean, tests, strategy, target, mutated, explanation))


# ============================================================================ off_by_one_boundary
P("count_passing_scores", "Exam Pass Counter",
  "Count scores that are at least the pass mark (a score equal to the pass mark passes).",
  "off_by_one_boundary",
  """def count_passing_scores(scores: list[int], pass_mark: int) -> int:
    count = 0
    for s in scores:
        if s >= pass_mark:
            count += 1
    return count
""",
  [("Mixed scores", "count_passing_scores([40, 75, 90, 30], 50)", False),
   ("All failing", "count_passing_scores([10, 20], 50)", False),
   ("Empty list", "count_passing_scores([], 50)", True),
   ("Edge: score exactly at pass mark counts", "count_passing_scores([50, 49, 51], 50)", True),
   ("All high", "count_passing_scores([99, 100], 60)", False)],
  "Strict comparison at threshold", "Score equal to pass mark",
  """def count_passing_scores(scores: list[int], pass_mark: int) -> int:
    count = 0
    for s in scores:
        if s > pass_mark:
            count += 1
    return count
""", "Uses `>` instead of `>=`, so a score exactly at the pass mark no longer passes.")

P("last_n_items", "Recent Activity Window",
  "Return the last n items of a list in original order (all items if n exceeds length, [] if n <= 0).",
  "off_by_one_boundary",
  """def last_n_items(items: list, n: int) -> list:
    if n <= 0:
        return []
    return items[-n:] if n < len(items) else list(items)
""",
  [("Take last two", "last_n_items([1, 2, 3, 4], 2)", False),
   ("n larger than list", "last_n_items([1, 2], 5)", True),
   ("n zero", "last_n_items([1, 2, 3], 0)", True),
   ("Take last one", "last_n_items(['a', 'b', 'c'], 1)", False),
   ("Take last three of five", "last_n_items([5, 6, 7, 8, 9], 3)", False)],
  "Zero excluded from the empty guard", "n equal to zero",
  """def last_n_items(items: list, n: int) -> list:
    if n < 0:
        return []
    return items[-n:] if n < len(items) else list(items)
""", "Guard uses `n < 0`, so n=0 falls through to items[-0:] and returns the whole list.")

P("days_in_range", "Inclusive Day Range Length",
  "Return how many days are in the inclusive range [start_day, end_day]; 0 if end_day < start_day.",
  "off_by_one_boundary",
  """def days_in_range(start_day: int, end_day: int) -> int:
    if end_day < start_day:
        return 0
    return end_day - start_day + 1
""",
  [("One week", "days_in_range(1, 7)", False),
   ("Edge: same day is one day", "days_in_range(5, 5)", True),
   ("Reversed range", "days_in_range(10, 3)", True),
   ("Month span", "days_in_range(1, 30)", False),
   ("Two days", "days_in_range(14, 15)", False)],
  "Exclusive instead of inclusive check", "Single-day range",
  """def days_in_range(start_day: int, end_day: int) -> int:
    if end_day <= start_day:
        return 0
    return end_day - start_day + 1
""", "Uses `<=` in the guard, so a single-day range returns 0 instead of 1.")

P("bucket_index", "Histogram Bucket Locator",
  "Return the bucket index for value given bucket width; values at or above max_value go in the last bucket (num_buckets - 1).",
  "off_by_one_boundary",
  """def bucket_index(value: float, width: float, num_buckets: int) -> int:
    idx = int(value // width)
    if idx >= num_buckets:
        return num_buckets - 1
    if idx < 0:
        return 0
    return idx
""",
  [("Second bucket", "bucket_index(15, 10, 5)", False),
   ("First bucket", "bucket_index(3, 10, 5)", False),
   ("Edge: exactly the upper limit", "bucket_index(50, 10, 5)", True),
   ("Negative clamps to 0", "bucket_index(-4, 10, 5)", True),
   ("Last real bucket", "bucket_index(45, 10, 5)", False)],
  "Clamp threshold off by one", "Value exactly at the upper limit",
  """def bucket_index(value: float, width: float, num_buckets: int) -> int:
    idx = int(value // width)
    if idx > num_buckets:
        return num_buckets - 1
    if idx < 0:
        return 0
    return idx
""", "Clamps only when `idx > num_buckets`, so value at the limit returns an out-of-range index 5.")

P("paginate", "Page Slice Extractor",
  "Return the items on 1-based page `page` with `per_page` items per page ([] if the page is out of range).",
  "off_by_one_boundary",
  """def paginate(items: list, page: int, per_page: int) -> list:
    if page < 1 or per_page < 1:
        return []
    start = (page - 1) * per_page
    return items[start:start + per_page]
""",
  [("First page", "paginate([1, 2, 3, 4, 5], 1, 2)", False),
   ("Second page and unit per_page", "[paginate([1, 2, 3, 4, 5], 2, 2), paginate([1, 2, 3], 2, 1)]", False),
   ("Partial last page", "paginate([1, 2, 3, 4, 5], 3, 2)", True),
   ("Invalid page or per_page", "[paginate([1, 2, 3], 0, 2), paginate([1, 2, 3], 1, 0), paginate([1, 2, 3], 1, -1)]", True),
   ("Page past end", "paginate([1, 2, 3], 5, 2)", True)],
  "Page end exclusive by one", "Full pages",
  """def paginate(items: list, page: int, per_page: int) -> list:
    if page < 1 or per_page < 1:
        return []
    start = (page - 1) * per_page
    return items[start:start + per_page - 1]
""", "Ends the slice one item early, so full pages lose their last item.")

P("ticket_price", "Age-Based Ticket Pricing",
  "Children under 12 pay 5, seniors aged 65 or more pay 6, everyone else pays 10.",
  "off_by_one_boundary",
  """def ticket_price(age: int) -> int:
    if age < 12:
        return 5
    if age >= 65:
        return 6
    return 10
""",
  [("Child", "ticket_price(8)", False),
   ("Adult", "ticket_price(30)", False),
   ("Edge: exactly 65 is a senior", "ticket_price(65)", True),
   ("Edge: exactly 12 is an adult", "ticket_price(12)", True),
   ("Senior", "ticket_price(80)", False)],
  "Senior threshold exclusive", "Age exactly 65",
  """def ticket_price(age: int) -> int:
    if age < 12:
        return 5
    if age > 65:
        return 6
    return 10
""", "Uses `age > 65`, so a 65-year-old is charged the adult price.")

P("find_insert_position", "Sorted Insert Position",
  "Return the index where target should be inserted into sorted list xs to keep it sorted (before equal elements).",
  "off_by_one_boundary",
  """def find_insert_position(xs: list[int], target: int) -> int:
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
""",
  [("Middle insert", "find_insert_position([1, 3, 5, 7], 4)", False),
   ("Insert at front", "find_insert_position([2, 4, 6], 1)", True),
   ("Insert at end", "find_insert_position([2, 4, 6], 9)", True),
   ("Edge: equal element goes before", "find_insert_position([1, 3, 3, 5], 3)", True),
   ("Empty list", "find_insert_position([], 3)", True)],
  "Comparison allows equality", "Target equal to existing elements",
  """def find_insert_position(xs: list[int], target: int) -> int:
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo
""", "Uses `<=`, so equal elements are skipped and the position lands after them.")

P("is_leap_year", "Leap Year Rule",
  "Gregorian leap year: divisible by 4, except centuries, unless divisible by 400.",
  "off_by_one_boundary",
  """def is_leap_year(year: int) -> bool:
    if year % 400 == 0:
        return True
    if year % 100 == 0:
        return False
    return year % 4 == 0
""",
  [("Regular leap year", "is_leap_year(2024)", False),
   ("Regular non-leap", "is_leap_year(2023)", False),
   ("Edge: century not leap", "is_leap_year(1900)", True),
   ("Edge: 400-year leap", "is_leap_year(2000)", True),
   ("Another non-leap", "is_leap_year(2019)", False)],
  "Century exception dropped", "Century years",
  """def is_leap_year(year: int) -> bool:
    if year % 400 == 0:
        return True
    return year % 4 == 0
""", "Drops the century exception, so 1900 is wrongly a leap year.")

# ============================================================================ empty_or_singleton_debt
P("average_or_none", "Safe Average",
  "Return the arithmetic mean of values, or None for an empty list.",
  "empty_or_singleton_debt",
  """def average_or_none(values: list[float]):
    if not values:
        return None
    return sum(values) / len(values)
""",
  [("Several values", "average_or_none([2, 4, 6])", False),
   ("Single value", "average_or_none([7])", True),
   ("Edge: empty list returns None", "average_or_none([])", True),
   ("Floats", "average_or_none([1.5, 2.5])", False),
   ("Negatives", "average_or_none([-2, 2, -4])", False)],
  "Empty guard returns zero", "Empty list",
  """def average_or_none(values: list[float]):
    if not values:
        return 0
    return sum(values) / len(values)
""", "Returns 0 for an empty list instead of None.")

P("first_word", "First Word Extractor",
  "Return the first whitespace-separated word of text, or '' if text has no words.",
  "empty_or_singleton_debt",
  """def first_word(text: str) -> str:
    parts = text.split()
    if not parts:
        return ''
    return parts[0]
""",
  [("Sentence", "first_word('hello big world')", False),
   ("Leading spaces", "first_word('   spaced out')", True),
   ("Single word", "first_word('alone')", True),
   ("Edge: only whitespace", "first_word('    ')", True),
   ("Tabs and newlines", "first_word('a\\tb\\nc')", False)],
  "Split on single space", "Leading or only whitespace",
  """def first_word(text: str) -> str:
    parts = text.split(' ')
    if not parts:
        return ''
    return parts[0]
""", "Splits on a literal space, so leading spaces produce '' as the first part.")

P("pairwise_differences", "Consecutive Differences",
  "Return differences between consecutive elements (xs[i+1] - xs[i]); [] for fewer than two elements.",
  "empty_or_singleton_debt",
  """def pairwise_differences(xs: list[int]) -> list[int]:
    return [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
""",
  [("Increasing", "pairwise_differences([1, 4, 9])", False),
   ("Mixed", "pairwise_differences([5, 3, 8, 8])", False),
   ("Edge: singleton gives []", "pairwise_differences([42])", True),
   ("Edge: empty gives []", "pairwise_differences([])", True),
   ("Two elements", "pairwise_differences([10, 7])", False)],
  "Singleton special-cased wrongly", "Single-element list",
  """def pairwise_differences(xs: list[int]) -> list[int]:
    if len(xs) == 1:
        return [0]
    return [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
""", "Returns [0] for a single element instead of an empty list.")

P("join_names", "Human-Readable Name List",
  "Join names as 'A', 'A and B', or 'A, B and C'; '' for no names.",
  "empty_or_singleton_debt",
  """def join_names(names: list[str]) -> str:
    if not names:
        return ''
    if len(names) == 1:
        return names[0]
    return ', '.join(names[:-1]) + ' and ' + names[-1]
""",
  [("Three names", "join_names(['Ann', 'Bob', 'Cid'])", False),
   ("Two names", "join_names(['Ann', 'Bob'])", False),
   ("Edge: one name", "join_names(['Ann'])", True),
   ("Edge: no names", "join_names([])", True),
   ("Four names", "join_names(['A', 'B', 'C', 'D'])", False)],
  "Singleton branch removed", "Single name",
  """def join_names(names: list[str]) -> str:
    if not names:
        return ''
    return ', '.join(names[:-1]) + ' and ' + names[-1]
""", "Without the singleton branch, one name becomes ' and Ann'.")

P("max_gap", "Largest Gap Between Sorted Values",
  "Return the largest difference between consecutive values after sorting; 0 for fewer than two values.",
  "empty_or_singleton_debt",
  """def max_gap(values: list[int]) -> int:
    if len(values) < 2:
        return 0
    s = sorted(values)
    return max(s[i + 1] - s[i] for i in range(len(s) - 1))
""",
  [("Unsorted input", "max_gap([10, 1, 4])", False),
   ("Two elements and even spacing", "[max_gap([9, 2]), max_gap([2, 4, 6, 8])]", False),
   ("Edge: singleton", "max_gap([5])", True),
   ("Edge: empty", "max_gap([])", True),
   ("Duplicates", "max_gap([3, 3, 9])", False)],
  "Guard only checks empty", "Single value",
  """def max_gap(values: list[int]) -> int:
    if not values:
        return 0
    s = sorted(values)
    return max(s[i + 1] - s[i] for i in range(len(s) - 1))
""", "Only guards the empty list; a single value calls max() on an empty sequence and raises.")

P("initials", "Name Initials",
  "Return the uppercase initials of each word in the name, e.g. 'ada lovelace' -> 'AL'; '' for an empty name.",
  "empty_or_singleton_debt",
  """def initials(name: str) -> str:
    return ''.join(w[0].upper() for w in name.split())
""",
  [("Two words", "initials('ada lovelace')", False),
   ("Three words", "initials('grace brewster hopper')", False),
   ("Edge: empty string", "initials('')", True),
   ("Single word", "initials('linus')", True),
   ("Extra spaces", "initials('  alan   turing ')", True)],
  "Split on single spaces", "Extra or missing spaces",
  """def initials(name: str) -> str:
    return ''.join(w[0].upper() for w in name.split(' '))
""", "Splitting on ' ' yields empty strings; indexing w[0] on '' raises for empty or padded names.")

P("median", "Median Value",
  "Return the median of a non-empty list; the mean of the two middle values for even length. Return None for an empty list.",
  "empty_or_singleton_debt",
  """def median(values: list[float]):
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2
""",
  [("Odd length", "median([3, 1, 2])", False),
   ("Even length", "median([4, 1, 3, 2])", False),
   ("Edge: single value", "median([9])", True),
   ("Edge: empty", "median([])", True),
   ("Two values", "median([10, 20])", False)],
  "Empty guard missing", "Empty list",
  """def median(values: list[float]):
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2
""", "Without the guard an empty list indexes s[-1] and raises IndexError.")

# ============================================================================ negative_or_zero_edge_debt
P("min_balance", "Lowest Account Balance",
  "Given a starting balance and a list of transactions, return the lowest balance reached (including the start).",
  "negative_or_zero_edge_debt",
  """def min_balance(start: int, transactions: list[int]) -> int:
    balance = start
    lowest = start
    for t in transactions:
        balance += t
        if balance < lowest:
            lowest = balance
    return lowest
""",
  [("Dips below zero then recovers", "min_balance(100, [-30, -150, 40])", False),
   ("Edge: only deposits keeps the start as minimum", "min_balance(10, [5, 5])", True),
   ("Goes negative", "min_balance(20, [-50, 10])", False),
   ("Edge: no transactions", "min_balance(7, [])", True),
   ("Starts at zero", "min_balance(0, [-1, 4])", False)],
  "Lowest initialised to zero", "Balances that never reach zero",
  """def min_balance(start: int, transactions: list[int]) -> int:
    balance = start
    lowest = 0
    for t in transactions:
        balance += t
        if balance < lowest:
            lowest = balance
    return lowest
""", "Initialises `lowest = 0`, so positive-only histories report 0 instead of the real minimum.")

P("safe_divide", "Safe Ratio",
  "Return numerator / denominator, or 0.0 when the denominator is zero.",
  "negative_or_zero_edge_debt",
  """def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator
""",
  [("Simple ratio", "safe_divide(10, 4)", False),
   ("Negative denominator", "safe_divide(9, -3)", True),
   ("Edge: zero denominator", "safe_divide(5, 0)", True),
   ("Zero numerator", "safe_divide(0, 8)", False),
   ("Fraction", "safe_divide(1, 8)", False)],
  "Guard treats negatives as zero", "Negative denominators",
  """def safe_divide(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator
""", "Uses `<= 0`, so negative denominators return 0.0 instead of the real ratio.")

P("largest_loss", "Largest Single-Day Loss",
  "Return the most negative daily change (as a negative number), or 0 if no day lost value.",
  "negative_or_zero_edge_debt",
  """def largest_loss(changes: list[int]) -> int:
    worst = 0
    for c in changes:
        if c < worst:
            worst = c
    return worst
""",
  [("Mixed changes", "largest_loss([5, -3, -8, 2])", False),
   ("No losses", "largest_loss([1, 2, 3])", True),
   ("Single loss", "largest_loss([-4])", False),
   ("Empty", "largest_loss([])", True),
   ("All losses", "largest_loss([-1, -9, -2])", False)],
  "Worst initialised to first element", "No losing day",
  """def largest_loss(changes: list[int]) -> int:
    if not changes:
        return 0
    worst = changes[0]
    for c in changes:
        if c < worst:
            worst = c
    return worst
""", "Starts from the first change, so a list with no losses returns a positive number instead of 0.")

P("sign_label", "Number Sign Label",
  "Return 'positive', 'negative' or 'zero' for an integer.",
  "negative_or_zero_edge_debt",
  """def sign_label(x: int) -> str:
    if x > 0:
        return 'positive'
    if x < 0:
        return 'negative'
    return 'zero'
""",
  [("Positive", "sign_label(5)", False),
   ("Negative", "sign_label(-2)", False),
   ("Edge: zero", "sign_label(0)", True),
   ("Unit positive boundary", "sign_label(1)", False),
   ("Large negative", "sign_label(-999)", False)],
  "Zero folded into positive", "Zero input",
  """def sign_label(x: int) -> str:
    if x >= 0:
        return 'positive'
    if x < 0:
        return 'negative'
    return 'zero'
""", "Uses `x >= 0`, so zero is labelled 'positive'.")

P("product_of_list", "List Product",
  "Return the product of all numbers; 1 for an empty list.",
  "negative_or_zero_edge_debt",
  """def product_of_list(xs: list[int]) -> int:
    result = 1
    for x in xs:
        result *= x
    return result
""",
  [("Positive numbers", "product_of_list([2, 3, 4])", False),
   ("Contains zero", "product_of_list([5, 0, 2])", True),
   ("Edge: empty list", "product_of_list([])", True),
   ("Negative numbers", "product_of_list([-2, 3])", True),
   ("Single number", "product_of_list([7])", False)],
  "Skips zeros", "List containing zero",
  """def product_of_list(xs: list[int]) -> int:
    result = 1
    for x in xs:
        if x:
            result *= x
    return result
""", "Skips falsy values, so a zero in the list no longer makes the product 0.")

P("clamp_temperature", "Sensor Temperature Clamp",
  "Clamp a temperature reading into [low, high]; low may be negative.",
  "negative_or_zero_edge_debt",
  """def clamp_temperature(t: float, low: float, high: float) -> float:
    if t < low:
        return low
    if t > high:
        return high
    return t
""",
  [("Inside range", "clamp_temperature(20, -10, 40)", False),
   ("Above range", "clamp_temperature(55, -10, 40)", False),
   ("Edge: below negative low", "clamp_temperature(-25, -10, 40)", True),
   ("Negative inside range", "clamp_temperature(-5, -10, 40)", True),
   ("Exactly high", "clamp_temperature(40, -10, 40)", False)],
  "Lower clamp uses max with zero", "Readings below zero",
  """def clamp_temperature(t: float, low: float, high: float) -> float:
    if t < max(low, 0):
        return max(low, 0)
    if t > high:
        return high
    return t
""", "Clamps against max(low, 0), so negative readings inside the range are raised to 0.")

P("max_profit_trade", "Best Single Trade",
  "Return the best profit from one buy then a later sell; return the least negative loss if every trade loses. Needs at least two prices.",
  "negative_or_zero_edge_debt",
  """def max_profit_trade(prices: list[int]) -> int:
    best = prices[1] - prices[0]
    lowest = prices[0]
    for p in prices[1:]:
        best = max(best, p - lowest)
        lowest = min(lowest, p)
    return best
""",
  [("Rising prices", "max_profit_trade([3, 5, 9])", False),
   ("Dip then rise", "max_profit_trade([7, 1, 5, 3, 6])", False),
   ("Edge: strictly falling", "max_profit_trade([9, 7, 4])", True),
   ("Two prices up", "max_profit_trade([1, 2])", False),
   ("Edge: flat prices", "max_profit_trade([4, 4, 4])", True)],
  "Best initialised to zero", "Strictly falling prices",
  """def max_profit_trade(prices: list[int]) -> int:
    best = 0
    lowest = prices[0]
    for p in prices[1:]:
        best = max(best, p - lowest)
        lowest = min(lowest, p)
    return best
""", "Initialises `best = 0`, so an all-losing series reports 0 instead of the least negative loss.")

# ============================================================================ precision_or_rounding_debt
P("split_bill", "Bill Splitter in Cents",
  "Split total_cents among n people; the first (total_cents % n) people pay one extra cent. Return the list of shares.",
  "precision_or_rounding_debt",
  """def split_bill(total_cents: int, n: int) -> list[int]:
    base, extra = divmod(total_cents, n)
    return [base + 1 if i < extra else base for i in range(n)]
""",
  [("Even split", "split_bill(900, 3)", False),
   ("Edge: remainder cents", "split_bill(1000, 3)", True),
   ("Single person", "split_bill(555, 1)", False),
   ("Edge: fewer cents than people", "split_bill(2, 4)", True),
   ("Another even split", "split_bill(1200, 4)", False)],
  "Float division then truncation", "Totals not divisible by n",
  """def split_bill(total_cents: int, n: int) -> list[int]:
    share = int(total_cents / n)
    return [share for _ in range(n)]
""", "Truncates a float share and drops the remainder, so the shares no longer add up to the total.")

P("percent_string", "Percentage Formatter",
  "Return ratio as a percentage string with one decimal place, e.g. 0.1234 -> '12.3%'.",
  "precision_or_rounding_debt",
  """def percent_string(ratio: float) -> str:
    return f'{ratio * 100:.1f}%'
""",
  [("Typical ratio", "percent_string(0.1234)", False),
   ("Whole percent", "percent_string(0.5)", False),
   ("Edge: rounds up", "percent_string(0.12351)", True),
   ("Zero", "percent_string(0.0)", False),
   ("Over one hundred", "percent_string(1.25)", False)],
  "Truncation instead of rounding", "Values that need rounding up",
  """def percent_string(ratio: float) -> str:
    return f'{int(ratio * 1000) / 10:.1f}%'
""", "Truncates to one decimal, so 12.351% becomes '12.3%' instead of '12.4%'.")

P("average_rating", "Star Rating Average",
  "Return the average rating rounded to one decimal place (0.0 for no ratings).",
  "precision_or_rounding_debt",
  """def average_rating(ratings: list[int]) -> float:
    if not ratings:
        return 0.0
    return round(sum(ratings) / len(ratings), 1)
""",
  [("Whole average", "average_rating([4, 4, 4])", False),
   ("Edge: needs rounding", "average_rating([5, 4, 4])", True),
   ("No ratings", "average_rating([])", True),
   ("Mixed", "average_rating([1, 5])", False),
   ("Edge: repeating decimal", "average_rating([5, 5, 4])", True)],
  "Integer division", "Non-integer averages",
  """def average_rating(ratings: list[int]) -> float:
    if not ratings:
        return 0.0
    return round(sum(ratings) // len(ratings), 1)
""", "Uses `//`, so 4.33 becomes 4 and 4.67 becomes 4.")

P("celsius_to_fahrenheit", "Temperature Converter",
  "Convert Celsius to Fahrenheit rounded to two decimals.",
  "precision_or_rounding_debt",
  """def celsius_to_fahrenheit(c: float) -> float:
    return round(c * 9 / 5 + 32, 2)
""",
  [("Freezing point", "celsius_to_fahrenheit(0)", False),
   ("Boiling point", "celsius_to_fahrenheit(100)", False),
   ("Edge: fractional result rounded to 2 decimals", "celsius_to_fahrenheit(37.33)", True),
   ("Negative forty", "celsius_to_fahrenheit(-40)", False),
   ("Edge: odd degree", "celsius_to_fahrenheit(21)", True)],
  "Rounds to whole degrees", "Results that are not whole numbers",
  """def celsius_to_fahrenheit(c: float) -> float:
    return round(c * 9 / 5 + 32)
""", "Drops the two-decimal precision and rounds to an integer, so 99.14 becomes 99.")

P("apply_tax", "Sales Tax Calculator",
  "Return price plus tax at rate_percent, rounded to cents (two decimals) using round().",
  "precision_or_rounding_debt",
  """def apply_tax(price: float, rate_percent: float) -> float:
    return round(price * (1 + rate_percent / 100), 2)
""",
  [("Ten percent", "apply_tax(100, 10)", False),
   ("Zero tax", "apply_tax(19.99, 0)", False),
   ("Edge: rounding to cents", "apply_tax(9.99, 8.25)", True),
   ("Whole result", "apply_tax(50, 20)", False),
   ("Edge: small price", "apply_tax(0.35, 18)", True)],
  "Integer-percent truncation", "Fractional tax rates",
  """def apply_tax(price: float, rate_percent: float) -> float:
    return round(price * (1 + int(rate_percent) / 100), 2)
""", "Truncates the tax rate to an integer, so 8.25% is charged as 8%.")

P("weighted_score", "Weighted Course Grade",
  "Return the weighted average of scores with integer weights, rounded to two decimals.",
  "precision_or_rounding_debt",
  """def weighted_score(scores: list[float], weights: list[int]) -> float:
    total_w = sum(weights)
    return round(sum(s * w for s, w in zip(scores, weights)) / total_w, 2)
""",
  [("Equal weights", "weighted_score([80, 90], [1, 1])", False),
   ("Edge: uneven weights", "weighted_score([70, 85, 90], [2, 3, 5])", True),
   ("Single score", "weighted_score([77], [4])", False),
   ("Edge: repeating decimal", "weighted_score([100, 0], [1, 2])", True),
   ("Same scores", "weighted_score([60, 60], [3, 7])", False)],
  "Floor division of weighted sum", "Non-integer averages",
  """def weighted_score(scores: list[float], weights: list[int]) -> float:
    total_w = sum(weights)
    return round(sum(s * w for s, w in zip(scores, weights)) // total_w, 2)
""", "Uses `//`, so 84.5 becomes 84 and 33.33 becomes 33.")

P("round_to_nearest", "Round to Nearest Step",
  "Round value to the nearest multiple of step (halves round up), e.g. 7 with step 5 -> 5, 8 -> 10.",
  "precision_or_rounding_debt",
  """def round_to_nearest(value: int, step: int) -> int:
    return ((value + step // 2) // step) * step
""",
  [("Round down", "round_to_nearest(7, 5)", False),
   ("Round up", "round_to_nearest(8, 5)", False),
   ("Edge: exact half rounds up", "round_to_nearest(25, 10)", True),
   ("Already multiple", "round_to_nearest(20, 5)", False),
   ("Edge: just below half", "round_to_nearest(14, 10)", False)],
  "Banker's rounding", "Exact halves",
  """def round_to_nearest(value: int, step: int) -> int:
    return round(value / step) * step
""", "Python's round() uses banker's rounding (half to even), so 25 with step 10 becomes 20 instead of 30.")

# ============================================================================ tie_breaker_or_duplicate_debt
P("most_frequent_word", "Most Frequent Word",
  "Return the most frequent word; on ties return the alphabetically smallest one. '' for empty input.",
  "tie_breaker_or_duplicate_debt",
  """def most_frequent_word(words: list[str]) -> str:
    if not words:
        return ''
    counts = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    return min(counts, key=lambda w: (-counts[w], w))
""",
  [("Clear winner not alphabetically first", "most_frequent_word(['apple', 'zoo', 'zoo', 'banana', 'zoo'])", False),
   ("Edge: tie picks alphabetical", "most_frequent_word(['pear', 'apple', 'pear', 'apple'])", True),
   ("Single word", "most_frequent_word(['solo'])", False),
   ("Empty", "most_frequent_word([])", True),
   ("Edge: tie with later first-seen", "most_frequent_word(['zeta', 'beta'])", True)],
  "Tie broken by first appearance", "Equal counts",
  """def most_frequent_word(words: list[str]) -> str:
    if not words:
        return ''
    counts = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    return max(counts, key=lambda w: counts[w])
""", "max() keeps the first-seen word on ties instead of the alphabetically smallest.")

P("unique_in_order", "Ordered Deduplication",
  "Remove duplicates while keeping the first occurrence order.",
  "tie_breaker_or_duplicate_debt",
  """def unique_in_order(items: list) -> list:
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
""",
  [("Numbers", "unique_in_order([3, 1, 3, 2, 1])", False),
   ("No duplicates", "unique_in_order([1, 2, 3])", False),
   ("Empty", "unique_in_order([])", True),
   ("Edge: order of first occurrence", "unique_in_order(['b', 'a', 'b', 'c', 'a'])", True),
   ("All same", "unique_in_order([7, 7, 7])", True)],
  "Set-based dedup loses order", "Order of first occurrence",
  """def unique_in_order(items: list) -> list:
    return sorted(set(items))
""", "sorted(set()) removes duplicates but returns sorted order, not first-occurrence order.")

P("rank_scores", "Competition Ranking",
  "Return competition ranks for scores (higher is better); equal scores share a rank and the next rank skips (1, 2, 2, 4).",
  "tie_breaker_or_duplicate_debt",
  """def rank_scores(scores: list[int]) -> list[int]:
    return [1 + sum(1 for o in scores if o > s) for s in scores]
""",
  [("Distinct scores", "rank_scores([50, 80, 70])", False),
   ("Edge: tie shares rank", "rank_scores([90, 85, 85, 70])", True),
   ("Single score", "rank_scores([10])", False),
   ("Edge: all tied", "rank_scores([5, 5, 5])", True),
   ("Two scores", "rank_scores([1, 2])", False)],
  "Ties counted as better", "Equal scores",
  """def rank_scores(scores: list[int]) -> list[int]:
    return [sum(1 for o in scores if o >= s) for s in scores]
""", "Counts tied scores as ahead, so tied players get a lower (larger-number) rank.")

P("count_distinct_pairs", "Distinct Pair Sum Counter",
  "Count distinct unordered value pairs (a, b) with a + b == target, a <= b, using each list position at most once per pair.",
  "tie_breaker_or_duplicate_debt",
  """def count_distinct_pairs(nums: list[int], target: int) -> int:
    seen = set()
    pairs = set()
    for x in nums:
        y = target - x
        if y in seen:
            pairs.add((min(x, y), max(x, y)))
        seen.add(x)
    return len(pairs)
""",
  [("Simple pairs", "count_distinct_pairs([1, 2, 3, 4], 5)", False),
   ("Edge: duplicate values counted once", "count_distinct_pairs([1, 1, 4, 4], 5)", True),
   ("No pairs", "count_distinct_pairs([1, 2], 10)", True),
   ("Edge: pair of equal values", "count_distinct_pairs([3, 3, 3], 6)", True),
   ("Negative numbers", "count_distinct_pairs([-1, 6, 2, 3], 5)", False)],
  "Counts every matching occurrence", "Repeated values",
  """def count_distinct_pairs(nums: list[int], target: int) -> int:
    seen = []
    count = 0
    for x in nums:
        if target - x in seen:
            count += 1
        seen.append(x)
    return count
""", "Counts every matching occurrence instead of distinct value pairs.")

P("latest_event_per_user", "Latest Event per User",
  "Given (user, timestamp, action) records, return {user: action} for each user's latest timestamp; on equal timestamps keep the later record.",
  "tie_breaker_or_duplicate_debt",
  """def latest_event_per_user(records: list[list]) -> dict:
    best = {}
    for user, ts, action in records:
        if user not in best or ts >= best[user][0]:
            best[user] = (ts, action)
    return {u: a for u, (t, a) in best.items()}
""",
  [("Two users", "latest_event_per_user([['u1', 1, 'login'], ['u2', 2, 'buy'], ['u1', 3, 'logout']])", False),
   ("Edge: equal timestamps keep later record", "latest_event_per_user([['u1', 5, 'a'], ['u1', 5, 'b']])", True),
   ("Out of order", "latest_event_per_user([['u1', 9, 'x'], ['u1', 2, 'y']])", False),
   ("Empty", "latest_event_per_user([])", True),
   ("Single record", "latest_event_per_user([['z', 0, 'init']])", False)],
  "Strict comparison on timestamp", "Equal timestamps",
  """def latest_event_per_user(records: list[list]) -> dict:
    best = {}
    for user, ts, action in records:
        if user not in best or ts > best[user][0]:
            best[user] = (ts, action)
    return {u: a for u, (t, a) in best.items()}
""", "Uses `>`, so on equal timestamps the earlier record wins.")

P("second_largest", "Second Largest Distinct Value",
  "Return the second largest distinct value, or None if there are fewer than two distinct values.",
  "tie_breaker_or_duplicate_debt",
  """def second_largest(xs: list[int]):
    distinct = sorted(set(xs), reverse=True)
    if len(distinct) < 2:
        return None
    return distinct[1]
""",
  [("Distinct values", "second_largest([4, 9, 1])", False),
   ("Edge: duplicate maximum", "second_largest([9, 9, 3])", True),
   ("All same", "second_largest([2, 2, 2])", True),
   ("Two values", "second_largest([5, 8])", False),
   ("Negatives", "second_largest([-1, -5, -3])", False)],
  "Duplicates not removed", "Repeated maximum",
  """def second_largest(xs: list[int]):
    distinct = sorted(xs, reverse=True)
    if len(distinct) < 2:
        return None
    return distinct[1]
""", "Without set(), a repeated maximum is returned as the second largest (and all-same lists return a value).")

P("merge_sorted_unique", "Merge Sorted Lists Without Duplicates",
  "Merge two sorted lists into one sorted list with duplicates removed.",
  "tie_breaker_or_duplicate_debt",
  """def merge_sorted_unique(a: list[int], b: list[int]) -> list[int]:
    i = j = 0
    out = []
    while i < len(a) or j < len(b):
        if j >= len(b) or (i < len(a) and a[i] <= b[j]):
            v = a[i]
            i += 1
        else:
            v = b[j]
            j += 1
        if not out or out[-1] != v:
            out.append(v)
    return out
""",
  [("Disjoint", "merge_sorted_unique([1, 3], [2, 4])", False),
   ("Edge: shared values", "merge_sorted_unique([1, 2, 5], [2, 5, 6])", True),
   ("One empty", "merge_sorted_unique([], [1, 2])", True),
   ("Edge: duplicates within a list", "merge_sorted_unique([1, 1, 2], [3])", True),
   ("Interleaved", "merge_sorted_unique([1, 4, 7], [2, 5, 8])", False)],
  "Duplicate check dropped", "Values present in both lists",
  """def merge_sorted_unique(a: list[int], b: list[int]) -> list[int]:
    i = j = 0
    out = []
    while i < len(a) or j < len(b):
        if j >= len(b) or (i < len(a) and a[i] <= b[j]):
            v = a[i]
            i += 1
        else:
            v = b[j]
            j += 1
        out.append(v)
    return out
""", "Appends every value, so shared and repeated values stay duplicated.")

# ============================================================================ state_accumulation_debt
P("running_totals", "Running Totals",
  "Return the running cumulative sums of a list.",
  "state_accumulation_debt",
  """def running_totals(xs: list[int]) -> list[int]:
    total = 0
    out = []
    for x in xs:
        total += x
        out.append(total)
    return out
""",
  [("Positive numbers", "running_totals([1, 2, 3])", False),
   ("Mixed signs", "running_totals([5, -2, 4])", False),
   ("Empty", "running_totals([])", True),
   ("Single", "running_totals([9])", True),
   ("Zeros", "running_totals([0, 0, 1])", False)],
  "Total reset inside loop", "Lists with more than one element",
  """def running_totals(xs: list[int]) -> list[int]:
    out = []
    for x in xs:
        total = 0
        total += x
        out.append(total)
    return out
""", "Resets `total` on every iteration, so each output is just the current element.")

P("collect_tags", "Tag Collector",
  "Return a new list containing the given tags followed by 'reviewed'. Each call must be independent.",
  "state_accumulation_debt",
  """def collect_tags(tags: list[str], extra: list[str] | None = None) -> list[str]:
    result = list(extra) if extra else []
    result.extend(tags)
    result.append('reviewed')
    return result
""",
  [("Basic call", "collect_tags(['bug'])", False),
   ("Edge: repeated calls stay independent", "[collect_tags(['a']), collect_tags(['b'])]", True),
   ("With extra", "collect_tags(['x'], ['pre'])", False),
   ("Empty tags", "collect_tags([])", True),
   ("Edge: three calls", "[len(collect_tags(['t'])) for _ in range(3)]", True)],
  "Mutable default argument", "Repeated calls",
  """def collect_tags(tags: list[str], extra: list[str] = []) -> list[str]:
    result = extra
    result.extend(tags)
    result.append('reviewed')
    return result
""", "Mutates a shared default list, so later calls see tags from earlier calls.")

P("cart_total_after_returns", "Cart Total with Returns",
  "Process (action, price) events where action is 'add' or 'return'; return the final cart total (never below 0).",
  "state_accumulation_debt",
  """def cart_total_after_returns(events: list[list]) -> int:
    total = 0
    for action, price in events:
        if action == 'add':
            total += price
        elif action == 'return':
            total -= price
    return max(total, 0)
""",
  [("Adds only", "cart_total_after_returns([['add', 10], ['add', 5]])", False),
   ("Edge: return reduces total", "cart_total_after_returns([['add', 10], ['return', 4]])", True),
   ("Empty", "cart_total_after_returns([])", True),
   ("Return everything", "cart_total_after_returns([['add', 7], ['return', 7]])", True),
   ("Unknown action ignored", "cart_total_after_returns([['add', 3], ['view', 99]])", False)],
  "Returns ignored", "Return events",
  """def cart_total_after_returns(events: list[list]) -> int:
    total = 0
    for action, price in events:
        if action == 'add':
            total += price
        elif action == 'return':
            total = total
    return max(total, 0)
""", "Return events no longer subtract from the total.")

P("longest_streak", "Longest Winning Streak",
  "Return the length of the longest run of consecutive 'W' results.",
  "state_accumulation_debt",
  """def longest_streak(results: list[str]) -> int:
    best = cur = 0
    for r in results:
        if r == 'W':
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best
""",
  [("Two streaks", "longest_streak(['W', 'W', 'L', 'W'])", False),
   ("Edge: streak broken then longer", "longest_streak(['W', 'L', 'W', 'W', 'W'])", True),
   ("No wins", "longest_streak(['L', 'L'])", True),
   ("All wins", "longest_streak(['W', 'W', 'W'])", False),
   ("Empty", "longest_streak([])", True)],
  "Counter not reset on loss", "Streaks separated by losses",
  """def longest_streak(results: list[str]) -> int:
    best = cur = 0
    for r in results:
        if r == 'W':
            cur += 1
            best = max(best, cur)
    return best
""", "Never resets the counter on a loss, so it counts total wins instead of the longest run.")

P("apply_discounts_once", "One-Time Discount Codes",
  "Apply each discount code at most once to a price (codes map to amounts); unknown codes are ignored. Price never below 0.",
  "state_accumulation_debt",
  """def apply_discounts_once(price: int, codes: list[str], table: dict) -> int:
    used = set()
    for c in codes:
        if c in table and c not in used:
            price -= table[c]
            used.add(c)
    return max(price, 0)
""",
  [("Single code", "apply_discounts_once(100, ['A'], {'A': 10})", False),
   ("Edge: repeated code used once", "apply_discounts_once(100, ['A', 'A'], {'A': 10})", True),
   ("Unknown code", "apply_discounts_once(50, ['Z'], {'A': 10})", True),
   ("Two codes", "apply_discounts_once(100, ['A', 'B'], {'A': 10, 'B': 5})", False),
   ("Floors at zero", "apply_discounts_once(8, ['A'], {'A': 10})", False)],
  "Used-set never updated", "Repeated codes",
  """def apply_discounts_once(price: int, codes: list[str], table: dict) -> int:
    used = set()
    for c in codes:
        if c in table and c not in used:
            price -= table[c]
    return max(price, 0)
""", "Never records used codes, so a repeated code is applied again.")

P("simulate_queue", "Ticket Queue Simulator",
  "Process operations: ('join', name) adds to the back, ('serve',) removes the front if any. Return the remaining queue.",
  "state_accumulation_debt",
  """def simulate_queue(ops: list[list]) -> list[str]:
    queue = []
    for op in ops:
        if op[0] == 'join':
            queue.append(op[1])
        elif op[0] == 'serve' and queue:
            queue.pop(0)
    return queue
""",
  [("Join only", "simulate_queue([['join', 'a'], ['join', 'b']])", False),
   ("Edge: serve removes front", "simulate_queue([['join', 'a'], ['join', 'b'], ['serve']])", True),
   ("Serve empty queue", "simulate_queue([['serve']])", True),
   ("Interleaved", "simulate_queue([['join', 'x'], ['serve'], ['join', 'y']])", False),
   ("Empty ops", "simulate_queue([])", False)],
  "Serves from the back", "Serving with more than one person waiting",
  """def simulate_queue(ops: list[list]) -> list[str]:
    queue = []
    for op in ops:
        if op[0] == 'join':
            queue.append(op[1])
        elif op[0] == 'serve' and queue:
            queue.pop()
    return queue
""", "pop() removes the newest arrival instead of the person at the front.")

P("inventory_levels", "Inventory Ledger",
  "Apply (item, delta) changes to a starting inventory dict and return a NEW dict; the input dict must not change.",
  "state_accumulation_debt",
  """def inventory_levels(start: dict, changes: list[list]) -> dict:
    stock = dict(start)
    for item, delta in changes:
        stock[item] = stock.get(item, 0) + delta
    return stock
""",
  [("Basic change", "inventory_levels({'a': 5}, [['a', -2]])", False),
   ("New item", "inventory_levels({}, [['b', 3]])", False),
   ("Edge: input dict unchanged", "(lambda s: (inventory_levels(s, [['a', 1]]), s))({'a': 1})", True),
   ("No changes", "inventory_levels({'x': 2}, [])", True),
   ("Several changes", "inventory_levels({'a': 1}, [['a', 1], ['a', 1], ['c', 4]])", False)],
  "Mutates the caller's dict", "Caller reuses the input dict",
  """def inventory_levels(start: dict, changes: list[list]) -> dict:
    stock = start
    for item, delta in changes:
        stock[item] = stock.get(item, 0) + delta
    return stock
""", "Aliases the input dict, so the caller's inventory is changed too.")

P("moving_average", "Moving Average Window",
  "Return the averages of each full window of size k over xs, rounded to two decimals ([] if k > len(xs)).",
  "state_accumulation_debt",
  """def moving_average(xs: list[float], k: int) -> list[float]:
    if k <= 0 or k > len(xs):
        return []
    window = sum(xs[:k])
    out = [round(window / k, 2)]
    for i in range(k, len(xs)):
        window += xs[i] - xs[i - k]
        out.append(round(window / k, 2))
    return out
""",
  [("Edge: sliding window with two-decimal rounding", "moving_average([1, 2, 4, 5], 3)", True),
   ("Window equals length with two-decimal rounding", "moving_average([1, 1, 2], 3)", True),
   ("Invalid k=0 or k too large", "[moving_average([1, 2], 0), moving_average([1, 2], 5)]", True),
   ("Single full window", "moving_average([2, 4], 2)", False),
   ("Window of one", "moving_average([4, 8], 1)", False)],
  "Old element never removed", "More than one window",
  """def moving_average(xs: list[float], k: int) -> list[float]:
    if k <= 0 or k > len(xs):
        return []
    window = sum(xs[:k])
    out = [round(window / k, 2)]
    for i in range(k, len(xs)):
        window += xs[i]
        out.append(round(window / k, 2))
    return out
""", "Never subtracts the element leaving the window, so later averages keep growing.")


# ============================================================================ build + validate
def _expected(clean: str, fn: str, call: str):
    ns: dict = {}
    exec(clean, ns)  # trusted, hand-written code
    return _normalize_value(eval(call, ns))


def build() -> int:
    original = json.loads(SRC.read_text(encoding="utf-8"))
    referee = DeterministicReferee()
    problems = list(original)
    used_names = {p["function_name"] for p in problems}
    errors = []
    for i, (fn, title, desc, defect, clean, tests, strategy, target, mutated, expl) in enumerate(PROBLEMS):
        pid = f"EXAM-TD-{107 + i}"
        if fn in used_names:
            errors.append(f"{pid}: duplicate function name {fn}")
        used_names.add(fn)
        test_cases = []
        for j, (tdesc, call, edge) in enumerate(tests, start=1):
            try:
                exp = _expected(clean, fn, call)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{pid} {fn}: clean code raised on {call}: {exc}")
                exp = None
            test_cases.append({"test_id": f"E{j}", "description": tdesc, "call_expr": call,
                               "expected_output": exp, "is_edge_case": edge})
        utc = [UnitTestCase(**t) for t in test_cases]
        clean_suite = referee.execute_test_suite(clean, utc)
        if clean_suite.passed_count != len(utc):
            errors.append(f"{pid} {fn}: clean passes {clean_suite.passed_count}/{len(utc)}")
        ok, reason, suite = referee.verify_bug_mutation(clean, mutated, utc)
        if not ok:
            errors.append(f"{pid} {fn}: mutation {reason} (failed {suite.failed_test_ids})")
        broken = suite.failed_count
        problems.append({
            "problem_id": pid,
            "title": title,
            "mlcq_category": CATEGORY_LABEL[defect],
            "severity": "major",
            "function_name": fn,
            "description": desc,
            "clean_code": clean,
            "test_cases": test_cases,
            "candidate_mutations": [{
                "mutation_id": f"EX{107 + i}_{defect.upper()}",
                "defect_type": defect,
                "strategy_name": strategy,
                "targeted_edge_case": target,
                "mutated_code": mutated,
                "explanation": expl,
                "expected_broken_count": broken,
            }],
        })
    if errors:
        print("VALIDATION ERRORS:")
        for e in errors:
            print("  -", e)
        return 1
    OUT.write_text(json.dumps(problems, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    from collections import Counter
    dist = Counter(p["candidate_mutations"][0]["defect_type"] for p in problems)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(problems)} problems; {dict(dist)}")
    return 0


if __name__ == "__main__":
    sys.exit(build())
