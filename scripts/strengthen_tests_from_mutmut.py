"""Strengthen ARES dataset 5-test suites using mutmut-guided edge cases (no clean_code edits).

Folds minimal extra official assertions (HumanEvalPack) and targeted boundary/branch
assertions (HumanEvalPack + Exam Pool 65) into the existing `T1..T5` test cases using
the repository's list-batch pattern (matching commit `d7d2605`).

Usage:
    .venv\\Scripts\\python.exe scripts\\strengthen_tests_from_mutmut.py
"""

from __future__ import annotations

import ast
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ares.models import CodeProblem  # noqa: E402
from ares.referee.deterministic_referee import (  # noqa: E402
    DeterministicReferee,
    _normalize_value,
    _run_single_test_in_ns,
)

HEP_POOL = ROOT / "ares" / "datasets" / "humanevalpack_arena_pool.json"
EXAM_65 = ROOT / "ares" / "datasets" / "exam_pool_65.json"
SCRATCH = Path(r"C:\Users\LENOVO\.gemini\antigravity\brain\18ca3883-ab06-439e-bd80-a0788c0ab904\scratch")
HEP_COVER_PLAN = SCRATCH / "hep_official_cover_plan.json"

# Targeted edge-case call expressions per problem_id (verified against clean_code at runtime)
HEP_EXTRA_CALLS: dict[str, list[str]] = {
    "HEP-124": [
        "valid_date('00-01-2000')",
        "valid_date('12-15-2000')",
        "valid_date('13-01-2000')",
        "valid_date('01-01-2000')",
        "valid_date('01-31-2000')",
        "valid_date('01-32-2000')",
        "valid_date('03-31-2000')",
        "valid_date('05-31-2000')",
        "valid_date('07-31-2000')",
        "valid_date('08-31-2000')",
        "valid_date('10-31-2000')",
        "valid_date('04-00-2000')",
        "valid_date('04-01-2000')",
        "valid_date('04-30-2000')",
        "valid_date('04-31-2000')",
        "valid_date('06-31-2000')",
        "valid_date('09-31-2000')",
        "valid_date('11-31-2000')",
        "valid_date('02-00-2000')",
        "valid_date('02-01-2000')",
        "valid_date('02-29-2000')",
        "valid_date('02-30-2000')",
        "valid_date('03-00-2000')",
        "valid_date('06-00-2000')",
        "valid_date('01-00-2000')",
        "valid_date('bad')",
        "valid_date('03-11-2000-1')",
        "valid_date(' 03-11-2000 ')",
    ],
    "HEP-081": [
        "numerical_letter_grade([4.0, 3.8, 3.7, 3.4, 3.3, 3.1, 3.0, 2.8, 2.7, 2.4, 2.3, 2.1, 2.0, 1.8, 1.7, 1.4, 1.3, 1.1, 1.0, 0.8, 0.7, 0.1, 0.0])",
    ],
    "HEP-099": [
        "closest_integer('14.50')",
        "closest_integer('14.500')",
        "closest_integer('-14.50')",
        "closest_integer('0.5')",
        "closest_integer('-0.5')",
        "closest_integer('10.0')",
        "closest_integer('1.49')",
        "closest_integer('1.51')",
        "closest_integer('-1.49')",
        "closest_integer('0.0')",
        "closest_integer('5')",
    ],
    "HEP-127": [
        "intersection((0, 0), (0, 0))",
        "intersection((0, 1), (0, 1))",
        "intersection((0, 2), (0, 2))",
        "intersection((0, 3), (0, 3))",
        "intersection((0, 4), (0, 4))",
        "intersection((0, 5), (0, 5))",
        "intersection((0, 9), (0, 9))",
        "intersection((5, 10), (1, 3))",
        "intersection((1, 4), (2, 3))",
    ],
    "HEP-156": [
        "int_to_mini_roman(1)",
        "int_to_mini_roman(4)",
        "int_to_mini_roman(5)",
        "int_to_mini_roman(9)",
        "int_to_mini_roman(10)",
        "int_to_mini_roman(40)",
        "int_to_mini_roman(50)",
        "int_to_mini_roman(90)",
        "int_to_mini_roman(100)",
        "int_to_mini_roman(400)",
        "int_to_mini_roman(500)",
        "int_to_mini_roman(900)",
        "int_to_mini_roman(1000)",
    ],
    "HEP-095": [
        "check_dict_case({})",
        "check_dict_case({'a': 1})",
        "check_dict_case({'A': 1})",
        "check_dict_case({'a': 1, 'B': 2})",
        "check_dict_case({'A': 1, 'b': 2})",
        "check_dict_case({'a': 1, 2: 'b'})",
        "check_dict_case({'A': 1, 2: 'b'})",
        "check_dict_case({'1': 'a'})",
    ],
    "HEP-105": [
        "by_length([1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 10, -1])",
    ],
    "HEP-118": [
        "get_closest_vowel('bAb')",
        "get_closest_vowel('bEb')",
        "get_closest_vowel('bIb')",
        "get_closest_vowel('bOb')",
        "get_closest_vowel('bUb')",
        "get_closest_vowel('bab')",
        "get_closest_vowel('beb')",
        "get_closest_vowel('bib')",
        "get_closest_vowel('bob')",
        "get_closest_vowel('bub')",
        "get_closest_vowel('ab')",
        "get_closest_vowel('a')",
        "get_closest_vowel('bAe')",
    ],
    "HEP-040": [
        "triples_sum_to_zero([0, 1, 2])",
        "triples_sum_to_zero([1, -2, 0])",
        "triples_sum_to_zero([2, -1, 5])",
        "triples_sum_to_zero([0, 0, 1])",
        "triples_sum_to_zero([1, -1, 0])",
    ],
    "HEP-140": [
        "fix_spaces('a b')",
        "fix_spaces('a  b')",
        "fix_spaces('a   b')",
        "fix_spaces('a   ')",
        "fix_spaces('a  ')",
        "fix_spaces('a ')",
    ],
    "HEP-072": [
        "will_it_fly([1, 2, 3, 2, 1], 10)",
        "will_it_fly([1, 2, 2, 1], 10)",
        "will_it_fly([1, 2, 3, 1], 10)",
        "will_it_fly([1, 3, 2, 1], 10)",
    ],
    "HEP-143": [
        "words_in_sentence('a ab abc abcd abcde')",
        "words_in_sentence('abcdefg abcdefghijklmnopqrstuvwxyz')",
    ],
    "HEP-019": [
        "sort_numbers('nine eight seven six five four three two one zero')",
        "sort_numbers('  two   one  ')",
    ],
    "HEP-020": [
        "find_closest_elements([1.0, 2.0, 2.0])",
        "find_closest_elements([-1.0, 1.0, 1.5])",
        "find_closest_elements([1.0, 1.2, 1.4])",
        "find_closest_elements([1.0])",
    ],
    "HEP-025": [
        "factorize(2)",
        "factorize(4)",
        "factorize(9)",
        "factorize(25)",
        "factorize(29)",
        "factorize(1)",
    ],
    "HEP-039": [
        "prime_fib(1)",
        "prime_fib(2)",
        "prime_fib(3)",
        "prime_fib(4)",
        "prime_fib(5)",
    ],
    "HEP-059": [
        "largest_prime_factor(2)",
        "largest_prime_factor(4)",
        "largest_prime_factor(15)",
        "largest_prime_factor(27)",
        "largest_prime_factor(13195)",
    ],
    "HEP-074": [
        "total_match(['ab', 'cd'], ['xyz', 'w'])",
        "total_match(['a'], ['b'])",
        "total_match(['hi', 'a'], ['x', 'yz'])",
        "total_match(['abc'], ['de', 'f'])",
    ],
    "HEP-075": [
        "is_multiply_prime(8)",
        "is_multiply_prime(12)",
        "is_multiply_prime(30)",
        "is_multiply_prime(100)",
        "is_multiply_prime(4)",
    ],
    "HEP-108": [
        "count_nums([0, -1, -10, -11, -12, 10])",
    ],
    "HEP-129": [
        "minPath([[1, 2], [3, 4]], 1)",
        "minPath([[1, 2], [3, 4]], 3)",
        "minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 2)",
    ],
    "HEP-154": [
        "cycpattern_check('abc', 'cba')",
        "cycpattern_check('abcd', 'cdab')",
        "cycpattern_check('ab', 'ab')",
        "cycpattern_check('a', 'ab')",
    ],
    "HEP-157": [
        "right_angle_triangle(5, 3, 4)",
        "right_angle_triangle(3, 5, 4)",
        "right_angle_triangle(3, 4, 5)",
        "right_angle_triangle(1, 2, 2)",
        "right_angle_triangle(2, 1, 2)",
        "right_angle_triangle(2, 2, 1)",
        "right_angle_triangle(2, 2, 2)",
    ],
    "HEP-046": [
        "fib4(0)",
        "fib4(1)",
        "fib4(2)",
        "fib4(3)",
        "fib4(4)",
        "fib4(5)",
        "fib4(6)",
    ],
    "HEP-089": [
        "encrypt('a z A !')",
        "encrypt('xyz')",
    ],
    "HEP-111": [
        "histogram('')",
        "histogram('  ')",
        "histogram('a a b c')",
        "histogram('a b  b')",
        "histogram('a\tb')",
    ],
    "HEP-131": [
        "digits(1)",
        "digits(2)",
        "digits(13)",
        "digits(246)",
        "digits(135)",
    ],
    "HEP-145": [
        "order_by_points([0, -1, -10, -11, 1, 10])",
    ],
    "HEP-141": [
        "file_name_check('a.txt')",
        "file_name_check('a.exe')",
        "file_name_check('a.dll')",
        "file_name_check('a.pdf')",
        "file_name_check('1234a.txt')",
        "file_name_check('1a.txt')",
        "file_name_check('a.b.txt')",
        "file_name_check('.txt')",
        "file_name_check('a123.txt')",
    ],
    "HEP-018": ["how_many_times('aa', 'a')", "how_many_times('abc', 'bc')"],
    "HEP-031": ["is_prime(1)", "is_prime(2)", "is_prime(3)", "is_prime(4)", "is_prime(9)"],
    "HEP-051": ["remove_vowels('aeiouAEIOUbcdf')"],
    "HEP-071": ["triangle_area(1, 2, 3)", "triangle_area(1, 3, 2)", "triangle_area(3, 1, 2)", "triangle_area(3, 4, 5)"],
    "HEP-087": ["get_row([[1, 2, 1], [1, 1]], 1)"],
    "HEP-094": ["skjkasdkd([0, 1, 2, 4, 7, 9, 11])", "skjkasdkd([4])", "skjkasdkd([15])", "skjkasdkd([0])"],
    "HEP-114": ["minSubArraySum([-1, -2, 3])", "minSubArraySum([5, 2, 4])"],
    "HEP-132": ["is_nested('[[]]')", "is_nested('[[][]]')", "is_nested('[]')"],
    "HEP-134": ["check_if_last_char_is_a_letter('a')", "check_if_last_char_is_a_letter('z')", "check_if_last_char_is_a_letter('{')", "check_if_last_char_is_a_letter('a b')", "check_if_last_char_is_a_letter('ab')"],
    "HEP-135": ["can_arrange([1, 2, 3])", "can_arrange([1, 3, 2, 4])", "can_arrange([2, 1, 3])", "can_arrange([1, 1])"],
    "HEP-137": ["compare_one('1,5', 1.5)", "compare_one(2, '1,9')", "compare_one(1, 2)"],
    "HEP-146": ["specialFilter([10, 11, 13, 15, 19, -15, 33])"],
    "HEP-150": ["x_or_y(1, 5, 9)", "x_or_y(2, 5, 9)", "x_or_y(4, 1, 2)", "x_or_y(9, 5, 9)"],
    "HEP-161": ["solve('aB1!')", "solve('1234')"],
    "HEP-000": ["has_close_elements([1.0, 1.5, 2.0], 0.5)"],
    "HEP-017": ["parse_music('o o| .| ')"],
    "HEP-036": ["fizz_buzz(78)", "fizz_buzz(79)", "fizz_buzz(11)"],
    "HEP-043": ["pairs_sum_to_zero([0, 1, 2])", "pairs_sum_to_zero([1, -1])"],
    "HEP-064": ["vowels_count('aeiouyAEIOUYbX')"],
    "HEP-066": ["digitSum('AZaz09')"],
    "HEP-067": ["fruit_distribution('0 apples and 0 oranges', 5)", "fruit_distribution('1\tapples and 0 oranges', 5)"],
    "HEP-068": ["pluck([1, 3, 0, 2, 0])", "pluck([2])"],
    "HEP-069": ["search([1, 2, 2, 3, 3, 3])"],
    "HEP-076": ["is_simple_power(2, 1)"],
    "HEP-078": ["hex_key('0123456789ABCDEF')"],
    "HEP-080": ["is_happy('aaa')", "is_happy('abc')", "is_happy('abcb')", "is_happy('aab')", "is_happy('ab')"],
    "HEP-086": ["anti_shuffle('dc ba')", "anti_shuffle('a  b')"],
    "HEP-088": ["sort_array([])", "sort_array([5])", "sort_array([2, 4, 3, 1])", "sort_array([2, 4, 3, 0, 1])"],
    "HEP-093": ["encode('aeiouAEIOUbcZ')", "encode('x')"],
    "HEP-096": ["count_up_to(0)", "count_up_to(1)", "count_up_to(2)", "count_up_to(3)", "count_up_to(5)"],
    "HEP-098": ["count_upper('AEIOUaeiouX')"],
    "HEP-103": ["rounded_avg(5, 5)"],
    "HEP-109": ["move_one_ball([])", "move_one_ball([1, 2, 3])", "move_one_ball([3, 1, 2])"],
    "HEP-117": ["select_words('aeiou bcd b', 1)"],
    "HEP-126": ["is_sorted([1, 2, 2, 3])", "is_sorted([1, 2, 2, 2])", "is_sorted([3, 1, 2])", "is_sorted([1])", "is_sorted([])"],
    "HEP-142": ["sum_squares([1, 2, 3, 4, 5])"],
    "HEP-148": ["bf('Mercury', 'Neptune')", "bf('Earth', 'Earth')"],
    "HEP-151": ["double_the_difference([0, 1, 2, 3, -1, 1.5])"],
    "HEP-159": ["eat(1, 2, 2)", "eat(1, 3, 2)"],
}

EXAM_EXTRA_CALLS: dict[str, list[str]] = {
    "MLCQ-TD-002": [
        "compute_percentile([10.0, 20.0, 30.0], 0)",
        "compute_percentile([10.0, 20.0, 30.0], -5)",
        "compute_percentile([10.0, 20.0, 30.0], 100)",
        "compute_percentile([10.0, 20.0, 30.0], 101)",
    ],
    "MLCQ-TD-003": [
        "count_allowed_requests([1, 2, 3], 3, 0)",
        "count_allowed_requests([1, 2, 3], 0, 2)",
        "count_allowed_requests([], 3, 2)",
    ],
    "MLCQ-TD-004": [
        "calculate_net_invoice([(100.0, 1)], 0.0)",
        "calculate_net_invoice([(50.0, 1)], 0.0)",
    ],
    "MLCQ-TD-006": [
        "select_top_anomalies([('a', 1.0)], 0)",
        "select_top_anomalies([('a', 1.0)], 1)",
    ],
    "MLCQ-TD-008": [
        "allocate_fifo_inventory([5, 5], 0)",
        "allocate_fifo_inventory([5, 5], -1)",
        "allocate_fifo_inventory([5, 5], 5)",
        "allocate_fifo_inventory([5, 5], 10)",
    ],
    "QUIX-007": [
        "get_factors(25)",
        "get_factors(49)",
        "get_factors(9)",
        "get_factors(2)",
        "get_factors(1)",
    ],
    "QUIX-011": [
        "knapsack(0, [[1, 10]])",
        "knapsack(1, [[1, 10]])",
        "knapsack(4, [[2, 3], [3, 4], [4, 5]])",
    ],
    "QUIX-012": [
        "kth([5, 1, 9, 3, 7], 0)",
        "kth([5, 1, 9, 3, 7], 1)",
        "kth([5, 1, 9, 3, 7], 4)",
    ],
    "QUIX-019": [
        "next_palindrome([9])",
        "next_palindrome([9, 9])",
        "next_palindrome([1, 2, 1])",
    ],
    "QUIX-008": ["hanoi(2)"],
    "QUIX-020": [
        "next_permutation([1, 2])",
        "next_permutation([1, 1, 2])",
        "next_permutation([2, 1, 2])",
        "next_permutation([1, 2, 2, 1])",
        "next_permutation([3, 2, 1])",
    ],
    "QUIX-028": ["sqrt(4, 0.0)"],
    "QUIX-022": [
        "possible_change(0, [1, 2])",
        "possible_change(-1, [1, 2])",
        "possible_change(1, [])",
    ],
    "QUIX-026": [
        "shunting_yard([1, '+', 2, '*', 3])",
        "shunting_yard([5, '-', 2, '*', 3])",
        "shunting_yard([6, '/', 2, '+', 1])",
    ],
    "QUIX-031": [
        "wrap('a b c d e', 3)",
        "wrap('abcdef', 3)",
    ],
    "CLNVUL-001": [
        "is_test_function_check('def test_a():\\n    pass')",
        "is_test_function_check('@pytest.mark.parametrize(\"x\", [1])\\ndef f(x):\\n    pass')",
        "is_test_function_check('@pytest.fixture\\ndef fx():\\n    pass')",
        "is_test_function_check('TEST(A, B)')",
    ],
    "CLNVUL-005": [
        "resolve_safe_export_path('/var/www', 'a/b/c.txt')",
        "resolve_safe_export_path('/var/www', 'a//b/./c.txt')",
        "resolve_safe_export_path('/var/www', 'dir/sub/')",
    ],
    "AGREEN-003": [
        "normalize_td_label('```python\\n3\\n```')",
        "normalize_td_label('you are a helpful assistant. 2')",
        "normalize_td_label('YOU ARE A HELPFUL ASSISTANT 4')",
        "normalize_td_label('rejected|1|Blob')",
        "normalize_td_label('987')",
    ],
    "AGREEN-010": [
        "extract_code_from_response('<think>line1\\nline2</think>\\ndef f():\\n    return 1')",
        "extract_code_from_response('```python\\nx = 1\\n```')",
        "extract_code_from_response('```python')",
        "extract_code_from_response('```python\\na\\n```\\n```python\\nb\\n```')",
        "extract_code_from_response('```\\npython\\nz = 3\\n```')",
        "extract_code_from_response('```\\npy\\nz = 4\\n```')",
        "extract_code_from_response('```\\njson\\n{\"k\": 1}\\n```')",
        "extract_code_from_response('class Foo:\\n    pass')",
        "extract_code_from_response('Here:\\nclass Foo:\\n    pass')",
        "extract_code_from_response('<think>a</think>\\nx = 1')",
    ],
    "AGREEN-011": [
        "extract_vulnerability_decision('{}')",
        "extract_vulnerability_decision('[]')",
        "extract_vulnerability_decision('[{}]')[0]",
        "extract_vulnerability_decision('[{\"reasoning\": \"r\"}]')",
        "extract_vulnerability_decision('[{\"vulnerability_detected\": false}]')",
        "extract_vulnerability_decision('123')",
    ],
}


def _dedupe_keep_order(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for x in items:
        s = x.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _fold_into_t5(
    prob: dict[str, Any],
    extras: list[str],
    ref: DeterministicReferee,
) -> bool:
    """Fold valid `extras` into `T5` (list expression) while preserving `len(test_cases) == 5`."""
    if not extras:
        return False
    clean_code = prob["clean_code"]
    t5 = prob["test_cases"][-1]
    setup_code = t5.get("setup_code") or ""

    # Dedupe against existing calls already present as substrings/expressions
    existing_text = "\n".join(tc["call_expr"] for tc in prob["test_cases"])
    valid_extras: list[str] = []
    for expr in _dedupe_keep_order(extras):
        if expr in existing_text:
            continue
        try:
            _run_single_test_in_ns(clean_code, expr, setup_code=setup_code)
            valid_extras.append(expr)
        except Exception:
            continue
    if not valid_extras:
        return False

    orig_expr = t5["call_expr"].strip()
    # Combine as a single list expression (matches repo commit d7d2605 convention)
    combined_expr = f"[{', '.join([orig_expr] + valid_extras)}]"
    try:
        combined_expected = _normalize_value(
            _run_single_test_in_ns(clean_code, combined_expr, setup_code=setup_code)
        )
    except Exception:
        return False

    # Verify JSON-serializability
    try:
        json.dumps(combined_expected, allow_nan=False)
    except (TypeError, ValueError):
        return False

    old_t5 = dict(t5)
    t5["call_expr"] = combined_expr
    t5["expected_output"] = combined_expected
    t5["is_edge_case"] = True
    if "mutmut" not in t5["description"].lower():
        t5["description"] = f"{t5['description']} (+ boundary checks)"

    # Verify clean code still passes 5/5 under DeterministicReferee
    p_obj = CodeProblem.model_validate(prob)
    cs = ref.execute_test_suite(p_obj.clean_code, p_obj.test_cases)
    if not cs.syntax_valid or cs.timed_out or cs.failed_count > 0:
        prob["test_cases"][-1] = old_t5
        return False
    return True


def _refresh_mutations(prob: dict[str, Any], ref: DeterministicReferee) -> None:
    existing = prob.get("candidate_mutations", [])
    if not existing:
        return
    p_obj = CodeProblem.model_validate(prob)
    new_muts = []
    for m in existing:
        ms = ref.execute_test_suite(m["mutated_code"], p_obj.test_cases)
        if ms.syntax_valid and not ms.timed_out and ms.failed_count >= 1:
            m["expected_broken_count"] = ms.failed_count
            m["targeted_edge_case"] = f"Breaks test(s) {ms.failed_test_ids}"
            new_muts.append(m)
    if new_muts:
        prob["candidate_mutations"] = new_muts
    else:
        raise RuntimeError(f"Mutation refresh left 0 valid failing mutations on {prob['problem_id']}!")


def main() -> None:
    ref = DeterministicReferee(min_broken_tests=1, max_broken_tests=2, timeout_seconds=3.0)
    plan = json.loads(HEP_COVER_PLAN.read_text(encoding="utf-8"))
    official_by_pid: dict[str, list[str]] = {}
    # Note: touched includes problems that hit 0 remaining (not in plan['remaining'])
    for r in plan["remaining"]:
        if r.get("chosen"):
            official_by_pid[r["problem_id"]] = [expr for expr, _ in r["chosen"]]

    # Also grab official assertions for problems that reached 0 remaining via plan['touched']
    raw_rows = {
        (f"HEP-{int(r['task_id'].split('/')[-1]):03d}" if r["task_id"].split("/")[-1].isdigit() else f"HEP-{r['task_id']}"): r
        for r in (
            json.loads(l)
            for l in (ROOT / "ares/datasets/humanevalpack/humanevalpack_python.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_humanevalpack_and_exam65 import _extract_pure_calls  # noqa: E402

    touched_pids = {row[0] for row in plan["touched"]}

    # 1. Strengthen HumanEvalPack
    hep = json.loads(HEP_POOL.read_text(encoding="utf-8"))
    hep_changed: list[str] = []
    for prob in hep:
        pid = prob["problem_id"]
        extras: list[str] = []
        if pid in official_by_pid:
            extras.extend(official_by_pid[pid])
        elif pid in touched_pids and pid in raw_rows:
            fn = prob["function_name"]
            raw = raw_rows[pid]
            all_calls = _extract_pure_calls(str(raw.get("test", "")), fn)
            for c in _extract_pure_calls(str(raw.get("example_test", "")), fn):
                if c not in all_calls:
                    all_calls.append(c)
            extras.extend(all_calls[:10])
        if pid in HEP_EXTRA_CALLS:
            extras.extend(HEP_EXTRA_CALLS[pid])
        if extras and _fold_into_t5(prob, extras, ref):
            _refresh_mutations(prob, ref)
            hep_changed.append(pid)

    HEP_POOL.write_text(json.dumps(hep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Strengthened {len(hep_changed)} HumanEvalPack problems: {hep_changed}")

    # 2. Strengthen Exam Pool 65
    exam = json.loads(EXAM_65.read_text(encoding="utf-8"))
    exam_changed: list[str] = []
    for prob in exam:
        pid = prob["problem_id"]
        extras = EXAM_EXTRA_CALLS.get(pid, [])
        if extras and _fold_into_t5(prob, extras, ref):
            _refresh_mutations(prob, ref)
            exam_changed.append(pid)

    EXAM_65.write_text(json.dumps(exam, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Strengthened {len(exam_changed)} Exam Pool 65 problems: {exam_changed}")

    (SCRATCH / "strengthened_modules.json").write_text(
        json.dumps({"hep": hep_changed, "exam65": exam_changed}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
