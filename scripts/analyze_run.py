#!/usr/bin/env python3
"""Read-only analysis of a finished ARES self-play run.

    uv run python scripts/analyze_run.py --outputs outputs_big100_qwen35_9b \
        --memory memory_big100_qwen35_9b

Reads self_play_turns.jsonl, external_exams.json, progress.json and the memory bundle
(cognee_portable_graph.json, plus a read-only SQLite consistency check). The only file
written is <outputs>/analysis_report.md. No LLM calls.

Every statement is tagged [measured] (computed from the logs/store), [reconstructed]
(replay of the repo's own retrieval code over the stored episodes: the run does not log what
was injected) or [inferred] (interpretation).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ares.datasets.loader import load_problems  # noqa: E402
from ares.memory.cognee_memory import CogneeMemoryManager  # noqa: E402
from ares.memory.reflexion import compute_compact_diff, extract_ast_features  # noqa: E402

CHARS_PER_TOKEN = 3.2  # same estimate the repo uses in memory_learning_report.json
NUM_CTX = 8192
WINDOW = 25
ATT_TAGS = ("[WINNING SUBTLE ATTACK", "[CAUGHT SUBTLE ATTACK", "[FAILED ATTACK")
DEF_TAGS = ("[VERIFIED REPAIR", "[FAILED REPAIR")

CATS = [
    ("A", "A  attacker produced no usable output"),
    ("B1", "B1 rejected: no-op, code identical to original"),
    ("B2", "B2 rejected: no-op, code changed but 0 tests broken"),
    ("B3", "B3 rejected: over-broken (>2 tests)"),
    ("B4", "B4 rejected: syntax error / timeout"),
    ("C", "C  valid attack, defender repaired all tests"),
    ("D1", "D1 valid, not repaired: empty/missing repaired_code"),
    ("D2", "D2 valid, not repaired: code unchanged"),
    ("D3", "D3 valid, not repaired: wrong fix (changed, still failing)"),
]


# ----------------------------------------------------------------------------- helpers
def norm_code(code: str | None) -> str:
    """Formatting/comment-insensitive code fingerprint (AST dump, else collapsed whitespace)."""
    code = code or ""
    try:
        return ast.dump(ast.parse(code))
    except SyntaxError:
        return " ".join(code.split())


def pct(n: int, d: int) -> str:
    return f"{n} ({100.0 * n / d:.0f}%)" if d else f"{n} (n/a)"


def toks(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_]+|\d+", text.lower()))


def jac(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def snip(text: str, n: int = 160) -> str:
    return " ".join(text.split())[:n]


def windows(max_turn: int) -> list[tuple[int, int]]:
    return [(s, min(s + WINDOW - 1, max_turn)) for s in range(1, max_turn + 1, WINDOW)]


# ----------------------------------------------------------------------------- loading
def load_run(out_dir: Path, mem_dir: Path) -> dict[str, Any]:
    turns = [
        json.loads(line)
        for line in (out_dir / "self_play_turns.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    exams_p = out_dir / "external_exams.json"
    exams = json.loads(exams_p.read_text(encoding="utf-8")) if exams_p.exists() else []
    progress_p = out_dir / "progress.json"
    progress = json.loads(progress_p.read_text(encoding="utf-8")) if progress_p.exists() else {}
    bundle = json.loads((mem_dir / "cognee_portable_graph.json").read_text(encoding="utf-8"))
    sqlite_eps = None
    sq = mem_dir / "ares_episodic_graph.sqlite3"
    if sq.exists():
        conn = sqlite3.connect(f"file:{sq}?mode=ro", uri=True)  # read-only
        try:
            sqlite_eps = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        finally:
            conn.close()
    return {"turns": turns, "exams": exams, "progress": progress, "bundle": bundle,
            "sqlite_episodes": sqlite_eps}


# ----------------------------------------------------------------------------- Part 1
def classify_turn(t: dict, clean_norm: str | None) -> dict[str, Any]:
    v, att, dfn = t["verdict"], t["attacker_output"], t["defender_output"]
    info: dict[str, Any] = {"turn_id": t["turn_id"], "problem_id": t["problem_id"],
                            "wrong_diagnosis": False}
    if v.get("attacker_llm_failed") or att.get("llm_no_output"):
        info["cat"] = "A"
        return info
    validity = v["attack_validity"]
    if validity == "invalid_no_op_attack":
        same = clean_norm is not None and norm_code(att["mutated_code"]) == clean_norm
        info["cat"] = "B1" if same else "B2"
    elif validity == "invalid_over_broken_attack":
        info["cat"] = "B3"
    elif validity == "invalid_syntax_or_timeout":
        info["cat"] = "B4"
    elif v.get("defense_repaired_all_tests"):
        info["cat"] = "C"
    else:
        rep = dfn.get("repaired_code") or ""
        if not rep.strip():
            info["cat"] = "D1"
        elif norm_code(rep) == norm_code(att["mutated_code"]):
            info["cat"] = "D2"
        else:
            info["cat"] = "D3"
    if validity == "valid_subtle_attack" and not v.get("classification_correct"):
        info["wrong_diagnosis"] = True
    return info


def part1(turns: list[dict], problems: dict[str, Any]) -> dict[str, Any]:
    infos = []
    for t in turns:
        p = problems.get(t["problem_id"])
        infos.append(classify_turn(t, norm_code(p.clean_code) if p else None))
    by_turn = {i["turn_id"]: i for i in infos}
    max_turn = max((t["turn_id"] for t in turns), default=0)
    wins = windows(max_turn)
    pids = sorted({t["problem_id"] for t in turns})

    overall = Counter(i["cat"] for i in infos)
    per_problem = {p: Counter(i["cat"] for i in infos if i["problem_id"] == p) for p in pids}
    per_window = {w: Counter(i["cat"] for i in infos if w[0] <= i["turn_id"] <= w[1]) for w in wins}

    defended = [t for t in turns if t["verdict"]["attack_validity"] == "valid_subtle_attack"
                and not t["verdict"].get("defender_skipped")]
    wrong_diag = sum(1 for i in infos if i["wrong_diagnosis"])
    d_total = sum(overall[c] for c in ("D1", "D2", "D3"))
    wrong_fix_right_diag = sum(1 for i in infos if i["cat"] == "D3" and not i["wrong_diagnosis"])
    wrong_diag_in_d = sum(1 for i in infos if i["cat"] in ("D1", "D2", "D3") and i["wrong_diagnosis"])

    # mutation diversity / repetition (attacker non-failures only)
    nonfail = [t for t in turns if by_turn[t["turn_id"]]["cat"] != "A"]
    seen: dict[str, set[str]] = defaultdict(set)
    repeats = Counter()
    visits = Counter()
    distinct_by_problem: dict[str, set[str]] = defaultdict(set)
    valid_seen: dict[str, set[str]] = defaultdict(set)
    valid_repeats = Counter()
    valid_visits = Counter()
    for t in nonfail:
        n = norm_code(t["attacker_output"]["mutated_code"])
        p = t["problem_id"]
        visits[p] += 1
        if n in seen[p]:
            repeats[p] += 1
        seen[p].add(n)
        distinct_by_problem[p].add(n)
        if t["verdict"]["attack_validity"] == "valid_subtle_attack":
            valid_visits[p] += 1
            if n in valid_seen[p]:
                valid_repeats[p] += 1
            valid_seen[p].add(n)
    all_distinct = {n for s in distinct_by_problem.values() for n in s}

    defect_att = Counter(t["attacker_output"]["injected_defect_type"] for t in nonfail)
    defect_gt = Counter(t["verdict"]["ground_truth_defect"] for t in defended)
    noop_copies = overall["B1"]
    noop_total = overall["B1"] + overall["B2"]

    def_win = {}
    for w in wins:
        ts = [t for t in defended if w[0] <= t["turn_id"] <= w[1]]
        def_win[w] = {
            "n": len(ts),
            "is_defective": sum(1 for t in ts if t["defender_output"].get("is_defective")),
            "cls_ok": sum(1 for t in ts if t["verdict"].get("classification_correct")),
            "repaired": sum(1 for t in ts if t["verdict"].get("defense_repaired_all_tests")),
        }
    return {
        "infos": infos, "max_turn": max_turn, "windows": wins, "problem_ids": pids,
        "overall": overall, "per_problem": per_problem, "per_window": per_window,
        "n_defended": len(defended),
        "defender_is_defective": sum(1 for t in defended if t["defender_output"].get("is_defective")),
        "defender_cls_ok": sum(1 for t in defended if t["verdict"].get("classification_correct")),
        "wrong_diagnosis_total": wrong_diag, "wrong_diag_in_d": wrong_diag_in_d, "d_total": d_total,
        "wrong_fix_right_diag": wrong_fix_right_diag,
        "def_win": def_win,
        "n_nonfail": len(nonfail), "distinct_total": len(all_distinct),
        "distinct_by_problem": {p: len(s) for p, s in distinct_by_problem.items()},
        "visits": visits, "repeats": repeats,
        "valid_visits": valid_visits, "valid_repeats": valid_repeats,
        "defect_att": defect_att, "defect_gt": defect_gt,
        "noop_copies": noop_copies, "noop_total": noop_total,
        "clean_known": all(p in problems for p in pids),
    }


# ----------------------------------------------------------------------------- Part 2
def reconstruct_retrieval(
    turns: list[dict], episodes: list[dict], problems: dict[str, Any], k: int, window: int
) -> dict[str, Any]:
    """Replay the repo's own retrieval functions turn by turn over the stored episodes."""
    tmp = Path(tempfile.mkdtemp(prefix="ares_analyze_"))
    try:
        mgr = CogneeMemoryManager(
            store_dir=tmp, backend="local_graph", enable_native_cognee=False,
            in_context_window=window, top_k_memories=k, auto_export=False,
        )
        eps_sorted = sorted(episodes, key=lambda e: e.get("turn_id", 0))
        att_ctx_full = [e.get("attacker_lesson", "") for e in eps_sorted]
        def_ctx_full = [e["defender_lesson"] for e in eps_sorted
                        if not e.get("defender_skipped") and e.get("defender_lesson")]
        recs: list[dict[str, Any]] = []
        for t in sorted(turns, key=lambda x: x["turn_id"]):
            p = problems.get(t["problem_id"])
            if p is None:
                continue
            before = [e for e in eps_sorted if e.get("turn_id", 0) < t["turn_id"]]
            mgr.episodes = before
            mgr.attacker_in_context = [e.get("attacker_lesson", "") for e in before][-window:]
            mgr.defender_in_context = [e["defender_lesson"] for e in before
                                       if not e.get("defender_skipped") and e.get("defender_lesson")][-window:]
            rec: dict[str, Any] = {"turn_id": t["turn_id"], "problem_id": t["problem_id"]}
            full_a = mgr.retrieve_attacker_memories(p)
            saved = mgr.attacker_in_context
            mgr.attacker_in_context = []
            ranked_a = mgr.retrieve_attacker_memories(p)
            mgr.attacker_in_context = saved
            rec["att"] = full_a
            rec["att_recent"] = [m for m in full_a if m not in ranked_a]
            rec["att_query_feats"] = sorted(set(extract_ast_features(p.clean_code)))
            defended = (t["verdict"]["attack_validity"] == "valid_subtle_attack"
                        and not t["verdict"].get("defender_skipped"))
            if defended:
                code = t["attacker_output"]["mutated_code"]
                full_d = mgr.retrieve_defender_memories(p, code, [])
                saved_d = mgr.defender_in_context
                mgr.defender_in_context = []
                ranked_d = mgr.retrieve_defender_memories(p, code, [])
                mgr.defender_in_context = saved_d
                rec["def"] = full_d
                rec["def_recent"] = [m for m in full_d if m not in ranked_d]
                rec["def_query_feats"] = sorted(set(extract_ast_features(code)))
                rec["needed_diff"] = compute_compact_diff(code, p.clean_code)
                rec["mut_norm"] = norm_code(code)
            recs.append(rec)
        return {"records": recs, "in_context_tail_att": att_ctx_full[-window:],
                "in_context_tail_def": def_ctx_full[-window:]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def part2(run: dict, turns: list[dict], problems: dict[str, Any], k: int, window: int) -> dict[str, Any]:
    bundle = run["bundle"]
    eps = sorted(bundle.get("episodes", []), key=lambda e: e.get("turn_id", 0))
    max_turn = max((t["turn_id"] for t in turns), default=0)
    wins = windows(max_turn)
    turn_by_id = {t["turn_id"]: t for t in turns}
    ep_turns = {e.get("turn_id") for e in eps}

    def is_def_item(e: dict) -> bool:
        return bool(e.get("defender_lesson")) and not e.get("defender_skipped") \
            and e.get("attack_validity") == "valid_subtle_attack"

    att_items = [e for e in eps if e.get("attacker_lesson")]
    def_items = [e for e in eps if is_def_item(e)]
    growth = []
    for w in wins:
        a = [e for e in att_items if e["turn_id"] <= w[1]]
        d = [e for e in def_items if e["turn_id"] <= w[1]]
        growth.append({
            "upto": w[1], "att_n": len(a), "def_n": len(d),
            "att_chars": sum(len(e["attacker_lesson"]) for e in a),
            "def_chars": sum(len(e["defender_lesson"]) for e in d),
        })
    store = {
        "episodes": len(eps), "att_items": len(att_items), "def_items": len(def_items),
        "att_chars": sum(len(e["attacker_lesson"]) for e in att_items),
        "def_chars": sum(len(e["defender_lesson"]) for e in def_items),
        "nodes": len(bundle.get("nodes", {})), "edges": len(bundle.get("edges", [])),
        "strategies": len(bundle.get("attacker_strategy_stats", {})),
        "def_knowledge": {d: v.get("encounters") for d, v in bundle.get("defender_repair_knowledge", {}).items()},
        "verified_repairs": sum(len(v.get("verified_repairs", {}))
                                for v in bundle.get("defender_repair_knowledge", {}).values()),
        "sqlite_episodes": run.get("sqlite_episodes"),
    }

    recon = reconstruct_retrieval(turns, eps, problems, k, window)
    recs = recon["records"]
    ep_lessons_att: dict[str, list[dict]] = defaultdict(list)
    ep_lessons_def: dict[str, list[dict]] = defaultdict(list)
    for e in eps:
        if e.get("attacker_lesson"):
            ep_lessons_att[e["attacker_lesson"]].append(e)
        if e.get("defender_lesson"):
            ep_lessons_def[e["defender_lesson"]].append(e)
    recon_ok = {
        "att_tail_matches_bundle": recon["in_context_tail_att"][-2:] == bundle.get("attacker_in_context", [])[-2:],
        "def_tail_matches_bundle": recon["in_context_tail_def"][-2:] == bundle.get("defender_in_context", [])[-2:]
        or not bundle.get("defender_in_context"),
    }

    def owner(s: str, tid: int, table: dict) -> dict | None:
        c = [e for e in table.get(s, []) if e.get("turn_id", 0) < tid]
        return c[-1] if c else None

    # per-turn injection stats
    inj = {"att_n": [], "att_chars": [], "def_n": [], "def_chars": []}
    for r in recs:
        inj["att_n"].append(len(r["att"]))
        inj["att_chars"].append(sum(len(m) for m in r["att"]))
        if "def" in r:
            inj["def_n"].append(len(r["def"]))
            inj["def_chars"].append(sum(len(m) for m in r["def"]))

    # ---- (1) role leakage
    static_leak_att_field = [e for e in eps if any((e.get("attacker_lesson") or "").startswith(t) for t in DEF_TAGS)]
    static_leak_def_field = [e for e in eps if any((e.get("defender_lesson") or "").startswith(t) for t in ATT_TAGS)]
    def_leaks, att_leaks = [], []
    for r in recs:
        for m in r.get("def", []):
            o_att = owner(m, r["turn_id"], ep_lessons_att)
            o_def = owner(m, r["turn_id"], ep_lessons_def)
            if m.startswith(ATT_TAGS) or (o_att is not None and o_def is None):
                def_leaks.append((r["turn_id"], m))
        for m in r["att"]:
            o_att = owner(m, r["turn_id"], ep_lessons_att)
            o_def = owner(m, r["turn_id"], ep_lessons_def)
            if m.startswith(DEF_TAGS) or (o_def is not None and o_att is None):
                att_leaks.append((r["turn_id"], m))
    by_design = {
        "att_lessons_with_defender_strategy": sum(1 for e in att_items if "Defender repaired it via" in e["attacker_lesson"]),
        "def_lessons_with_groundtruth_defect_label": sum(1 for e in def_items if "Defect: " in e["defender_lesson"]),
    }

    # ---- (2) cross-problem retrieval
    cross = {"att": [], "def": []}
    same = {"att": 0, "def": 0}
    total_items = {"att": 0, "def": 0}
    for r in recs:
        for role, key, table, qf_key in (("att", "att", ep_lessons_att, "att_query_feats"),
                                         ("def", "def", ep_lessons_def, "def_query_feats")):
            for m in r.get(key, []):
                o = owner(m, r["turn_id"], table)
                if o is None:
                    continue
                total_items[role] += 1
                recent = m in r.get(f"{key}_recent", [])
                if o["problem_id"] == r["problem_id"]:
                    same[role] += 1
                else:
                    sim = jac(set(r[qf_key]), set(o.get("ast_features", [])))
                    cross[role].append({"turn": r["turn_id"], "problem": r["problem_id"],
                                        "src_turn": o["turn_id"], "src_problem": o["problem_id"],
                                        "ast_jaccard": round(sim, 2), "recent_slot": recent,
                                        "snippet": snip(m)})
    cross_stats = {}
    for role in ("att", "def"):
        c = cross[role]
        cross_stats[role] = {
            "total": total_items[role], "same_problem": same[role], "cross": len(c),
            "similar_ge_0.5": sum(1 for x in c if x["ast_jaccard"] >= 0.5),
            "low_sim_lt_0.5": sum(1 for x in c if x["ast_jaccard"] < 0.5),
            "recency_slot": sum(1 for x in c if x["recent_slot"]),
        }

    # ---- (3) same-problem solution already in memory (defender)
    sol = {"defended_turns": 0, "same_problem_repaired_lesson": 0, "exact_needed_diff_in_memory": 0,
           "same_mutation_seen_before_and_repaired": 0}
    sol_examples = []
    prior_repaired: dict[tuple[str, str], int] = {}
    for t in sorted(turns, key=lambda x: x["turn_id"]):
        r = next((x for x in recs if x["turn_id"] == t["turn_id"]), None)
        v = t["verdict"]
        if r is not None and "def" in r:
            sol["defended_turns"] += 1
            repaired_same = [owner(m, t["turn_id"], ep_lessons_def) for m in r["def"]]
            repaired_same = [o for o in repaired_same
                             if o and o["problem_id"] == t["problem_id"] and o.get("defense_repaired_all_tests")]
            if repaired_same:
                sol["same_problem_repaired_lesson"] += 1
            exact = [o for o in repaired_same if o.get("repair_diff") and o["repair_diff"] == r["needed_diff"]]
            if exact:
                sol["exact_needed_diff_in_memory"] += 1
                if len(sol_examples) < 3:
                    sol_examples.append({"turn": t["turn_id"], "problem": t["problem_id"],
                                         "from_turn": exact[0]["turn_id"],
                                         "diff": snip(exact[0]["repair_diff"])})
            if (t["problem_id"], r["mut_norm"]) in prior_repaired:
                sol["same_mutation_seen_before_and_repaired"] += 1
        if v["attack_validity"] == "valid_subtle_attack" and not v.get("defender_skipped") \
                and v.get("defense_repaired_all_tests"):
            prior_repaired.setdefault((t["problem_id"], norm_code(t["attacker_output"]["mutated_code"])), t["turn_id"])

    # ---- (4) duplicates / near duplicates
    def dup_stats(items: list[str]) -> dict[str, Any]:
        cnt = Counter(items)
        exact_dups = sum(c - 1 for c in cnt.values() if c > 1)
        uniq = list(cnt)
        tk = [toks(u) for u in uniq]
        near = []
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                s = jac(tk[i], tk[j])
                if s >= 0.9:
                    near.append((round(s, 2), uniq[i], uniq[j]))
        return {"items": len(items), "exact_duplicates": exact_dups, "near_dup_pairs_ge_0.9": len(near),
                "examples": [(s, snip(a, 110), snip(b, 110)) for s, a, b in near[:3]]}

    dups = {"attacker": dup_stats([e["attacker_lesson"] for e in att_items]),
            "defender": dup_stats([e["defender_lesson"] for e in def_items])}
    near_in_retrieval = 0
    for r in recs:
        for key in ("att", "def"):
            ms = r.get(key, [])
            tk = [toks(m) for m in ms]
            if any(jac(tk[i], tk[j]) >= 0.9 for i in range(len(ms)) for j in range(i + 1, len(ms))):
                near_in_retrieval += 1

    # ---- (5) rejected / failed turns in memory
    infos = {i["turn_id"]: i for i in part1(turns, problems)["infos"]}
    ep_by_turn = {e["turn_id"]: e for e in eps}
    write_rows = []
    for code, label in CATS:
        ts = [tid for tid, i in infos.items() if i["cat"] == code]
        if not ts:
            continue
        es = [ep_by_turn[x] for x in ts if x in ep_by_turn]
        write_rows.append({
            "cat": label, "turns": len(ts), "episodes": len(es),
            "att_lesson": sum(1 for e in es if e.get("attacker_lesson")),
            "def_lesson": sum(1 for e in es if e.get("defender_lesson")),
            "with_memory_ids": sum(1 for x in ts if turn_by_id[x].get("cognee_memory_ids")),
        })

    # ---- early vs late
    visits_by_problem: dict[str, list[dict]] = defaultdict(list)
    for t in sorted(turns, key=lambda x: x["turn_id"]):
        visits_by_problem[t["problem_id"]].append(t)

    def agg(ts: list[dict]) -> dict[str, int]:
        valid = [t for t in ts if t["verdict"]["attack_validity"] == "valid_subtle_attack"]
        return {"visits": len(ts), "valid": len(valid),
                "no_output": sum(1 for t in ts if infos[t["turn_id"]]["cat"] == "A"),
                "repaired": sum(1 for t in valid if t["verdict"].get("defense_repaired_all_tests"))}

    early_late = {}
    for p, ts in sorted(visits_by_problem.items()):
        early_late[p] = {"first3": agg(ts[:3]), "last3": agg(ts[-3:]), "n_visits": len(ts)}
    pooled = {"first3": Counter(), "last3": Counter()}
    for v in early_late.values():
        for w in ("first3", "last3"):
            pooled[w].update(v[w])

    return {
        "store": store, "growth": growth, "inj": inj, "recon_ok": recon_ok,
        "k": k, "window": window,
        "static_leak_att_field": static_leak_att_field, "static_leak_def_field": static_leak_def_field,
        "def_leaks": def_leaks, "att_leaks": att_leaks, "by_design": by_design,
        "cross": cross, "cross_stats": cross_stats, "sol": sol, "sol_examples": sol_examples,
        "dups": dups, "near_in_retrieval": near_in_retrieval, "write_rows": write_rows,
        "early_late": early_late, "pooled": pooled, "n_recs": len(recs),
        "n_sets": sum(1 + ("def" in r) for r in recs),
    }


# ----------------------------------------------------------------------------- report
class Report:
    """Collects sections once; renders to rich (terminal) and markdown."""

    def __init__(self) -> None:
        self.items: list[tuple] = []

    def h(self, text: str, level: int = 2) -> None:
        self.items.append(("h", text, level))

    def p(self, text: str) -> None:
        self.items.append(("p", text))

    def table(self, title: str, headers: list[str], rows: list[list[Any]]) -> None:
        self.items.append(("t", title, headers, [[str(c) for c in r] for r in rows]))

    def markdown(self) -> str:
        out: list[str] = []
        for it in self.items:
            if it[0] == "h":
                out.append(f"{'#' * it[2]} {it[1]}\n")
            elif it[0] == "p":
                out.append(it[1] + "\n")
            else:
                _, title, headers, rows = it
                out.append(f"**{title}**\n")
                out.append("| " + " | ".join(headers) + " |")
                out.append("|" + "|".join("---" for _ in headers) + "|")
                for r in rows:
                    out.append("| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in r) + " |")
                out.append("")
        return "\n".join(out) + "\n"

    def print_rich(self) -> None:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        for it in self.items:
            if it[0] == "h":
                console.rule(f"[bold]{it[1]}[/bold]")
            elif it[0] == "p":
                console.print(it[1], highlight=False, markup=False)
            else:
                _, title, headers, rows = it
                tb = Table(title=title, header_style="bold cyan")
                for h in headers:
                    tb.add_column(h, overflow="fold")
                for r in rows:
                    tb.add_row(*[c.replace("[", "\\[") for c in r])
                console.print(tb)


def build_report(run: dict, p1: dict, p2: dict, meta: dict[str, Any]) -> Report:
    rep = Report()
    turns = run["turns"]
    rep.h("ARES run analysis (read-only)", 1)
    rep.p(f"Outputs: `{meta['out']}` | Memory: `{meta['mem']}` | turns logged: {len(turns)} | "
          f"progress.json status: {run['progress'].get('status', 'n/a')} | retrieval top_k={p2['k']}, "
          f"in-context window={p2['window']}.\n"
          "Tags: [measured] computed from logs/store; [reconstructed] replay of the repo's retrieval "
          "code over stored episodes (injection is NOT logged); [inferred] interpretation.")

    # ---- discovery
    rep.h("Step 0 - how memory is structured (read from code)")
    rep.p(
        "[measured, from code] ONE shared store (CogneeMemoryManager, local_graph backend: in-memory dicts, "
        "mirrored to SQLite `ares_episodic_graph.sqlite3` and `cognee_portable_graph.json`). There are no separate "
        "attacker/defender databases. The unit is an *episode* (one per recorded turn) holding BOTH "
        "`attacker_lesson` and `defender_lesson`. A role is selected at retrieval time by which field is read, "
        "not by a tag on the item: `retrieve_attacker_memories` reads `attacker_lesson` of all episodes "
        "(ranked 0.65*AST-feature Jaccard + 0.35*token Jaccard, +0.25/+0.15 for valid attacks that won/were caught, "
        "+0.20 same problem, at most 1 invalid-attack lesson), plus the last 2 `attacker_in_context` lessons. "
        "`retrieve_defender_memories` reads `defender_lesson` only from episodes that are valid attacks the "
        "defender actually played (+0.25 if repaired, no same-problem bonus), plus the last 2 filtered "
        "`defender_in_context` lessons. Output is capped at top_k+2 strings; those strings are what get rendered "
        "into the system prompt.\n"
        "Role-specific side stores: `attacker_strategy_stats` (attacker) and `defender_repair_knowledge` "
        "(defender; holds full `verified_repairs[function_name]` code, but this is read only by the offline "
        "`adaptive_local` defender, never injected into LLM prompts).\n"
        "Per-turn logged memory fields: only `cognee_memory_ids` (IDs of nodes WRITTEN that turn). "
        "What was RETRIEVED/injected per turn is not logged (no `attacker_memories`/`defender_memories` in the "
        "JSONL; LangGraph state held them but is not persisted), so Part 2 injection numbers are reconstructed.")

    # ---- Part 1
    rep.h("Part 1 - turn outcomes [measured]")
    wins = p1["windows"]
    n = len(turns)
    rows = []
    for code, label in CATS:
        rows.append([label, pct(p1["overall"][code], n)] +
                    [pct(p1["per_window"][w][code], sum(p1["per_window"][w].values())) for w in wins])
    rows.append(["B  all rejections (B1-B4)",
                 pct(sum(p1["overall"][c] for c in ("B1", "B2", "B3", "B4")), n)] +
                [pct(sum(p1["per_window"][w][c] for c in ("B1", "B2", "B3", "B4")),
                     sum(p1["per_window"][w].values())) for w in wins])
    rows.append(["D  all valid-not-repaired (D1-D3)", pct(p1["d_total"], n)] +
                [pct(sum(p1["per_window"][w][c] for c in ("D1", "D2", "D3")),
                     sum(p1["per_window"][w].values())) for w in wins])
    rep.table("Outcome categories: overall and per 25-turn window (exclusive categories)",
              ["Category", f"Overall (n={n})"] + [f"T{a}-{b} (n={sum(p1['per_window'][(a, b)].values())})" for a, b in wins],
              rows)

    pids = p1["problem_ids"]
    rows = []
    for code, label in CATS:
        rows.append([label] + [pct(p1["per_problem"][p][code], sum(p1["per_problem"][p].values())) for p in pids])
    rows.append(["turns on problem"] + [sum(p1["per_problem"][p].values()) for p in pids])
    rep.table("Outcome categories per problem", ["Category"] + [p.replace("MLCQ-", "") for p in pids], rows)

    rep.p(f"D subset [measured]: of {p1['d_total']} valid-but-not-repaired turns, wrong defect diagnosis "
          f"(classification_correct=False) in {p1['wrong_diag_in_d']}; wrong fix (D3) with CORRECT diagnosis in "
          f"{p1['wrong_fix_right_diag']}. Over ALL {p1['n_defended']} defended turns, wrong defect-type diagnosis "
          f"occurred in {p1['wrong_diagnosis_total']}."
          + ("" if p1["clean_known"] else
             "\nWARNING: some problem ids were not found in the arena dataset, so B1 (identical to original) "
             "could not be separated from B2 for them."))

    rows = []
    for w in wins:
        d = p1["def_win"][w]
        rows.append([f"T{w[0]}-{w[1]}", d["n"], pct(d["is_defective"], d["n"]), pct(d["cls_ok"], d["n"]),
                     pct(d["repaired"], d["n"])])
    rows.append(["overall", p1["n_defended"], pct(p1["defender_is_defective"], p1["n_defended"]),
                 pct(p1["defender_cls_ok"], p1["n_defended"]),
                 pct(p1["overall"]["C"], p1["n_defended"])])
    rep.table("Defender on defended (valid-attack) turns",
              ["Window", "defended turns", "said is_defective=True", "defect type correct", "repaired all tests"], rows)

    rows = []
    for p in pids:
        rows.append([p, p1["visits"][p], p1["distinct_by_problem"].get(p, 0), p1["repeats"][p],
                     p1["valid_visits"][p], p1["valid_repeats"][p]])
    rows.append(["ALL", p1["n_nonfail"], p1["distinct_total"], sum(p1["repeats"].values()),
                 sum(p1["valid_visits"].values()), sum(p1["valid_repeats"].values())])
    rep.table("Mutation diversity (normalised AST; attacker non-failures only)",
              ["Problem", "attacker outputs", "distinct codes", "repeats of an earlier code (same problem)",
               "valid attacks", "valid attacks repeating an earlier valid code"], rows)
    rep.p(f"[measured] No-ops that merely copy the original code (B1): {p1['noop_copies']} of "
          f"{p1['noop_total']} no-op rejections, i.e. {pct(p1['noop_copies'], p1['n_nonfail'])} of the "
          f"{p1['n_nonfail']} attacker non-failures.")
    rep.table("Defect-type distribution (attacker-claimed type on non-failures | referee ground truth on defended turns)",
              ["Defect type", "attacker non-failures", "defended turns (ground truth)"],
              [[d, p1["defect_att"][d], p1["defect_gt"][d]]
               for d in sorted(set(p1["defect_att"]) | set(p1["defect_gt"]))])

    # ---- Part 2
    s = p2["store"]
    rep.h("Part 2 - memory use")
    rep.table("Final memory store [measured]", ["Item", "Value"], [
        ["episodes (bundle)", s["episodes"]], ["episodes (SQLite, read-only check)", s["sqlite_episodes"]],
        ["attacker lessons (retrievable)", s["att_items"]],
        ["defender lessons (retrievable: valid + played)", s["def_items"]],
        ["KG nodes / edges", f"{s['nodes']} / {s['edges']}"],
        ["tracked attack strategies", s["strategies"]],
        ["defender encounters per defect type", json.dumps(s["def_knowledge"])],
        ["stored verified full-code repairs", s["verified_repairs"]],
        ["attacker lesson chars (est. tokens)", f"{s['att_chars']} (~{int(s['att_chars'] / CHARS_PER_TOKEN)})"],
        ["defender lesson chars (est. tokens)", f"{s['def_chars']} (~{int(s['def_chars'] / CHARS_PER_TOKEN)})"],
    ])
    rep.table("Growth by turn [measured]",
              ["Up to turn", "attacker lessons", "defender lessons", "att chars", "def chars"],
              [[g["upto"], g["att_n"], g["def_n"], g["att_chars"], g["def_chars"]] for g in p2["growth"]])

    inj = p2["inj"]

    def stat(xs: list[int]) -> str:
        return f"mean {sum(xs) / len(xs):.1f} / max {max(xs)}" if xs else "n/a"

    rep.table("Injected into prompts per turn [reconstructed]",
              ["Role", "turns", "items per prompt", "chars per prompt", "est. tokens max (of 8192 ctx)"],
              [["attacker", len(inj["att_n"]), stat(inj["att_n"]), stat(inj["att_chars"]),
                int(max(inj["att_chars"], default=0) / CHARS_PER_TOKEN)],
               ["defender", len(inj["def_n"]), stat(inj["def_n"]), stat(inj["def_chars"]),
                int(max(inj["def_chars"], default=0) / CHARS_PER_TOKEN)]])
    rep.p(f"Reconstruction check [measured]: rebuilt in-context tails equal the exported bundle's "
          f"(attacker: {p2['recon_ok']['att_tail_matches_bundle']}, defender: {p2['recon_ok']['def_tail_matches_bundle']}). "
          "Memory text is only part of the prompt (system prompt, problem, code add more); the repo's own "
          "memory_learning_report.json estimates the largest full prompt separately. Ranking is deterministic, "
          "so reconstruction is exact unless the repo's retrieval code or config changed since the run.")

    rep.h("Contamination checks", 3)
    sl = len(p2["static_leak_att_field"]) + len(p2["static_leak_def_field"])
    rep.table("(1) Role leakage", ["Check", "Count"], [
        ["stored: defender-style text in an attacker_lesson field", len(p2["static_leak_att_field"])],
        ["stored: attacker-style text in a defender_lesson field", len(p2["static_leak_def_field"])],
        ["retrieved by defender but attacker-only/attacker-tagged [reconstructed]", len(p2["def_leaks"])],
        ["retrieved by attacker but defender-only/defender-tagged [reconstructed]", len(p2["att_leaks"])],
        ["by design: attacker lessons quoting the Defender's repair strategy", p2["by_design"]["att_lessons_with_defender_strategy"]],
        ["by design: defender lessons carrying the ground-truth defect label", p2["by_design"]["def_lessons_with_groundtruth_defect_label"]],
    ])
    for label, lst in (("defender prompt leak example", p2["def_leaks"]), ("attacker prompt leak example", p2["att_leaks"])):
        for tid, m in lst[:3]:
            rep.p(f"- {label}, turn {tid}: {snip(m)}")
    if sl == 0 and not p2["def_leaks"] and not p2["att_leaks"]:
        rep.p("[inferred] No leakage found; this is structural because roles are separated by field at retrieval time. "
              "The 'by design' rows are real information crossings, not bugs: attackers learn what the defender did, "
              "defenders see the category label.")

    for role, name in (("att", "attacker"), ("def", "defender")):
        c = p2["cross_stats"][role]
        rep.p(f"(2) Cross-problem retrieval, {name} [reconstructed]: {c['total']} retrieved items traced to an episode; "
              f"same problem {pct(c['same_problem'], c['total'])}, other problem {pct(c['cross'], c['total'])}; of the "
              f"cross-problem items, AST-Jaccard >=0.5 (structurally similar, ranking intent) {c['similar_ge_0.5']}, "
              f"<0.5 (noise) {c['low_sim_lt_0.5']}, via the 'most recent 2' slot (recency, not similarity) {c['recency_slot']}. "
              "(0.5 is my threshold.)")
        for x in p2["cross"][role][:3]:
            rep.p(f"  - turn {x['turn']} ({x['problem']}) got memory from turn {x['src_turn']} ({x['src_problem']}), "
                  f"AST-Jaccard {x['ast_jaccard']}, recency-slot={x['recent_slot']}: {x['snippet']}")

    so = p2["sol"]
    rep.table("(3) Solution of the current problem already in memory (defender) [reconstructed]", ["Measure", "Count"], [
        ["defended turns", so["defended_turns"]],
        ["retrieved memory includes an earlier verified repair of the SAME problem", pct(so["same_problem_repaired_lesson"], so["defended_turns"])],
        ["...whose patch diff equals exactly the diff needed to fix THIS mutation", pct(so["exact_needed_diff_in_memory"], so["defended_turns"])],
        ["this exact mutation (normalised) was already seen and repaired earlier [measured]", pct(so["same_mutation_seen_before_and_repaired"], so["defended_turns"])],
    ])
    for x in p2["sol_examples"]:
        rep.p(f"- turn {x['turn']} ({x['problem']}): memory from turn {x['from_turn']} holds the exact fix diff: {x['diff']}")
    rep.p("[inferred] Arena problems repeat (turn_id modulo list length) and memory is shared, so an earlier verified fix "
          "of the same problem being retrievable is expected. It means arena win rates are NOT a pure generalisation "
          "test; only the external exams (disjoint problems) are.")

    rows = []
    for role in ("attacker", "defender"):
        d = p2["dups"][role]
        rows.append([role, d["items"], d["exact_duplicates"], d["near_dup_pairs_ge_0.9"]])
    rep.table("(4) Duplicates [measured] (near = token-Jaccard >=0.9 between distinct lesson texts)",
              ["Role", "lessons", "exact duplicates", "near-duplicate pairs"], rows)
    for role in ("attacker", "defender"):
        for sc, a, b in p2["dups"][role]["examples"]:
            rep.p(f"- {role} near-dup ({sc}): A: {a} | B: {b}")
    rep.p(f"Retrieved sets containing >=1 near-duplicate pair [reconstructed]: {p2['near_in_retrieval']} "
          f"(out of {p2['n_sets']} attacker+defender prompt sets over {p2['n_recs']} turns).")

    rep.table("(5) Are rejected / LLM-failed turns written to memory? [measured]",
              ["Turn category", "turns", "episodes written", "with attacker lesson", "with defender lesson", "turns with cognee_memory_ids"],
              [[w["cat"], w["turns"], w["episodes"], w["att_lesson"], w["def_lesson"], w["with_memory_ids"]]
               for w in p2["write_rows"]])
    rep.p("README claims: LLM-failed turns produce no memory lesson; rejected attacks write ONLY the attacker lesson. "
          "Compare with the table above: that holds iff category A has 0 episodes and categories B1-B4 have 0 defender lessons. "
          "[inferred] Rejected attacks do enter memory as attacker 'FAILED ATTACK' lessons (and strategy stats), "
          "limited to 1 slot per attacker retrieval.")

    # early vs late
    rep.h("Early vs late visits per problem (descriptive, NOT causal: there is no memory-OFF control)", 3)
    rows = []
    for pid, v in p2["early_late"].items():
        f, l = v["first3"], v["last3"]
        rows.append([pid, v["n_visits"],
                     f"{pct(f['valid'], f['visits'])}", f"{pct(l['valid'], l['visits'])}",
                     f"{pct(f['repaired'], f['valid'])}", f"{pct(l['repaired'], l['valid'])}"])
    f, l = p2["pooled"]["first3"], p2["pooled"]["last3"]
    rows.append(["POOLED", "", pct(f["valid"], f["visits"]), pct(l["valid"], l["visits"]),
                 pct(f["repaired"], f["valid"]), pct(l["repaired"], l["valid"])])
    rep.table("First 3 vs last 3 visits [measured]",
              ["Problem", "visits", "attacker valid (first3)", "attacker valid (last3)",
               "defender fix rate of valid (first3)", "defender fix rate of valid (last3)"], rows)
    rep.p("'attacker valid' denominators are all visits (LLM-failed visits count as not valid). "
          "[inferred] Samples of <=3 per cell are tiny. Differences can come from memory, LLM sampling noise, or the "
          "problem itself; with no memory-OFF arm they cannot be attributed to memory.")

    # exams
    rep.h("External exams [measured]", 3)
    rows = [[e["after_turn"], e["num_exam_problems"], e["attacker_valid_subtle_rate"],
             e["attacker_avg_broken_tests"], e.get("defender_bug_detection_rate"), e["defender_full_repair_rate"],
             e["defender_classification_accuracy"], e["defender_combined_score"],
             e.get("defender_avg_test_pass_rate"), e.get("defender_clean_control_pass_rate"),
             e.get("defender_false_positive_rate"), e["cognee_knowledge_nodes"]] for e in run["exams"]]
    rep.table("Exam metrics (%, unseen problems)",
              ["After turn", "n", "att valid", "att avg broken", "def detect", "def full repair", "def classif",
               "def combined", "def avg test pass", "clean ctrl pass", "false pos", "KG nodes"], rows)
    return rep


# ----------------------------------------------------------------------------- main
def analyze(out_dir: Path, mem_dir: Path, problems: list, k: int = 4, window: int = 6) -> tuple[Report, dict]:
    run = load_run(out_dir, mem_dir)
    pm = {p.problem_id: p for p in problems}
    p1 = part1(run["turns"], pm)
    p2 = part2(run, run["turns"], pm, k, window)
    rep = build_report(run, p1, p2, {"out": str(out_dir), "mem": str(mem_dir)})
    return rep, {"run": run, "part1": p1, "part2": p2}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="outputs_big100_qwen35_9b")
    ap.add_argument("--memory", default="memory_big100_qwen35_9b")
    ap.add_argument("--dataset", default=None, help="Arena dataset (default: configs/game_config.yaml path)")
    ap.add_argument("--report", default=None, help="default: <outputs>/analysis_report.md")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--window", type=int, default=None)
    args = ap.parse_args(argv)

    from ares.cli import load_game_config

    cfg = load_game_config(None)
    k = args.top_k or int(cfg.get("memory", {}).get("top_k_memories", 4))
    window = args.window or int(cfg.get("self_play", {}).get("in_context_history_window", 6))
    dataset = args.dataset or cfg.get("datasets", {}).get("self_play_dataset_path")
    if dataset and not Path(dataset).is_absolute():
        dataset = str(REPO_ROOT / dataset)
    problems = load_problems(path=dataset, exam=False)

    out_dir, mem_dir = Path(args.outputs), Path(args.memory)
    rep, _ = analyze(out_dir, mem_dir, problems, k, window)
    rep.print_rich()
    report_path = Path(args.report) if args.report else out_dir / "analysis_report.md"
    report_path.write_text(rep.markdown(), encoding="utf-8")
    print(f"\nReport written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
