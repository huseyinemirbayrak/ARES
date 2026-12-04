#!/usr/bin/env python3
"""Read-only visual viewer for ARES self-play logs.

Usage (from the ARES repo root):
    uv run python show_turns.py outputs_qwen35_9b
    uv run python show_turns.py outputs_qwen35_9b --turn 1
    uv run python show_turns.py outputs_qwen35_9b --pause      # Enter = next turn

It only READS: <outputs_dir>/self_play_turns.jsonl and the arena dataset
(default ares/datasets/mlcq_technical_debt_suite.json) to get the original code
and the test list. It never calls a model.
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

from rich.console import Console, Group
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

DEFAULT_DATASET = "ares/datasets/mlcq_technical_debt_suite.json"


def load_problems(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else data.get("problems", [])
    return {p.get("problem_id") or p.get("id"): p for p in items}


def load_turns(outputs: Path) -> list[dict]:
    f = outputs / "self_play_turns.jsonl"
    if not f.exists():
        sys.exit(f"Not found: {f}")
    return [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]


def code_block(code: str, title: str, style: str) -> Panel:
    return Panel(
        Syntax(code.rstrip() + "\n", "python", line_numbers=True, theme="monokai", word_wrap=True),
        title=title,
        border_style=style,
    )


def diff_panel(old: str, new: str, title: str) -> Panel:
    old_l, new_l = old.rstrip().splitlines(), new.rstrip().splitlines()
    out = Text()
    changed = 0
    for line in difflib.unified_diff(old_l, new_l, lineterm="", n=2):
        if line.startswith(("---", "+++")):
            continue
        if line.startswith("@@"):
            out.append(line + "\n", style="dim cyan")
        elif line.startswith("+"):
            out.append(line + "\n", style="bold green")
            changed += 1
        elif line.startswith("-"):
            out.append(line + "\n", style="bold red")
            changed += 1
        else:
            out.append(line + "\n", style="dim")
    if changed == 0:
        out = Text("(no change: code is identical)", style="yellow")
    return Panel(out, title=title, border_style="white")


def tests_table(tests: list[dict], suite: dict | None, label: str) -> Table:
    t = Table(title=label, show_lines=False, expand=False)
    t.add_column("Test", style="bold")
    t.add_column("Call")
    t.add_column("Expected")
    t.add_column("Result", justify="center")
    failed = set((suite or {}).get("failed_test_ids", []))
    passed = set((suite or {}).get("passed_test_ids", []))
    for tc in tests:
        tid = tc.get("test_id", "?")
        if suite is None:
            mark = "n/a"
        elif tid in failed:
            mark = "[bold red]FAIL[/]"
        elif tid in passed:
            mark = "[green]pass[/]"
        else:
            mark = "?"
        t.add_row(tid, str(tc.get("call_expr", "")), repr(tc.get("expected_output")), mark)
    return t


def render_turn(console: Console, turn: dict, problems: dict) -> None:
    pid = turn.get("problem_id", "?")
    prob = problems.get(pid, {})
    original = prob.get("clean_code", "")
    tests = prob.get("test_cases", [])
    att = turn.get("attacker_output", {}) or {}
    dfn = turn.get("defender_output", {}) or {}
    ver = turn.get("verdict", {}) or {}
    mutated = att.get("mutated_code", "")
    repaired = dfn.get("repaired_code", "")

    winner = str(ver.get("winner", "?")).upper()
    colour = {"DEFENDER": "green", "ATTACKER": "red", "REJECTED": "yellow"}.get(winner, "white")
    console.rule(f"[bold]Turn {turn.get('turn_id')}  |  {pid}  |  {turn.get('problem_title', '')}[/]")
    console.print(
        f"[dim]ELO  attacker {turn.get('attacker_elo_after', '?'):.0f}  "
        f"defender {turn.get('defender_elo_after', '?'):.0f}[/]  "
        f"winner: [bold {colour}]{winner}[/]"
        if isinstance(turn.get("attacker_elo_after"), (int, float))
        else f"winner: [bold {colour}]{winner}[/]"
    )

    # 1. original vs injected
    if original:
        console.print(code_block(original, "ORIGINAL (correct) code", "green"))
    if mutated:
        console.print(code_block(mutated, "ATTACKER: injected (buggy) code", "red"))
        if original:
            console.print(diff_panel(original, mutated, "What the attacker changed (red = removed, green = added)"))
    else:
        console.print(Panel("Attacker returned no code.", border_style="yellow"))

    console.print(
        Panel(
            Group(
                Text(f"Defect type : {att.get('injected_defect_type', 'n/a')}"),
                Text(f"Target case : {att.get('targeted_edge_case', 'n/a')}"),
                Text(f"Strategy    : {att.get('attack_strategy', 'n/a')}"),
                Text(f"Explanation : {att.get('explanation', 'n/a')}"),
            ),
            title="ATTACKER: reasoning",
            border_style="red",
        )
    )

    # 2. referee on the buggy code
    a_suite = ver.get("attacker_suite_result")
    if tests:
        console.print(tests_table(tests, a_suite, "REFEREE: tests on the buggy code"))
    if a_suite:
        console.print(f"[dim]validity: {ver.get('attack_validity', 'n/a')}  "
                      f"broken: {a_suite.get('failed_count')}/{a_suite.get('total_tests')}[/]")

    if dfn.get("skipped") or not repaired:
        console.print(Panel("Defender did not run (attack rejected or no output).", border_style="yellow"))
        return

    # 3. defender
    console.print(
        Panel(
            Group(
                Text(f"Bug found?   : {dfn.get('is_defective')}"),
                Text(f"Defect type  : {dfn.get('predicted_defect_type', 'n/a')}"),
                Text(f"Bug line     : {dfn.get('defect_location_line', 'n/a')}"),
                Text(f"Diagnosis    : {dfn.get('diagnosis', 'n/a')}"),
                Text(f"Strategy     : {dfn.get('defense_strategy', 'n/a')}"),
            ),
            title="DEFENDER: reasoning",
            border_style="blue",
        )
    )
    console.print(code_block(repaired, "DEFENDER: repaired code", "blue"))
    if mutated:
        console.print(diff_panel(mutated, repaired, "What the defender changed (red = removed, green = added)"))

    # 4. referee after repair
    d_suite = ver.get("defender_suite_result")
    if tests:
        console.print(tests_table(tests, d_suite, "REFEREE: tests after the repair"))
    fixed = ver.get("defense_repaired_all_tests")
    console.print(
        Panel(
            f"Repaired all tests: {'YES' if fixed else 'NO'}   |   winner: {winner}",
            border_style=colour,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outputs", help="outputs directory that contains self_play_turns.jsonl")
    ap.add_argument("--dataset", default=DEFAULT_DATASET, help="arena dataset json (for original code and tests)")
    ap.add_argument("--turn", type=int, default=None, help="show only this turn")
    ap.add_argument("--pause", action="store_true", help="press Enter between turns")
    args = ap.parse_args()

    console = Console()
    problems = load_problems(Path(args.dataset)) if Path(args.dataset).exists() else {}
    if not problems:
        console.print(f"[yellow]Dataset not found ({args.dataset}); original code and test list will be missing.[/]")
    turns = load_turns(Path(args.outputs))
    if args.turn is not None:
        turns = [t for t in turns if t.get("turn_id") == args.turn]
    for turn in turns:
        render_turn(console, turn, problems)
        if args.pause and sys.stdin.isatty():
            input("\n[Enter = next turn] ")


if __name__ == "__main__":
    main()
