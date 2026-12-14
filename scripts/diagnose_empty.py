#!/usr/bin/env python3
"""Diagnose why the ARES attacker LLM (qwen3.5:9b via Ollama) sometimes returns an empty response.

Sends REAL attacker prompts (built with the repo's own AttackerAgent.build_prompts) straight to
Ollama /api/chat, in several payload variants that each differ from the repo baseline in one thing,
and records what comes back. Read-only with respect to the repo; writes only diagnostics/<ts>/.

    uv run python scripts/diagnose_empty.py                     # full matrix (default 90 calls)
    uv run python scripts/diagnose_empty.py --summarize diagnostics/<ts>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VARIANTS = {
    "A": "baseline",
    "B": "format_off",
    "C": "think_default",
    "D": "bigger_num_predict",
    "E": "format_off+bigger_num_predict",
    "F": "num_ctx_16384",
}


# ----------------------------------------------------------------------------- pure functions
def baseline_num_predict(user_prompt: str) -> int:
    """Exactly the repo's formula in LocalLLMClient.generate_json."""
    est_code_tokens = max(256, len(user_prompt) // 4)
    return min(1792, max(768, est_code_tokens + 350))


def build_payload(variant: str, model: str, system_prompt: str, user_prompt: str,
                  temperature: float, num_ctx: int) -> dict[str, Any]:
    """Repo baseline payload with exactly one change per variant."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": user_prompt}],
        "format": "json",
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": num_ctx,
                    "num_predict": baseline_num_predict(user_prompt)},
    }
    if model.rsplit("/", 1)[-1].lower().startswith("qwen3"):
        payload["think"] = False
    if variant in ("B", "E"):
        payload.pop("format")
    if variant == "C":
        payload.pop("think", None)
    if variant in ("D", "E"):
        payload["options"]["num_predict"] = 4096
    if variant == "F":
        payload["options"]["num_ctx"] = 16384
    return payload


def compute_metrics(record: dict[str, Any]) -> dict[str, Any]:
    """Derive per-call metrics from one raw.jsonl record ({'response': ollama json} or {'error': str})."""
    from ares.agents.llm_client import extract_json_object

    resp = record.get("response")
    m: dict[str, Any] = {"error": record.get("error"), "wall_s": record.get("wall_s", 0.0)}
    if not isinstance(resp, dict):
        m.update(content_len=0, empty=False, thinking_len=0, done_reason=None, eval_count=None,
                 prompt_eval_count=None, json_ok=False, code_ok=False, has_response=False)
        return m
    msg = resp.get("message") or {}
    content = msg.get("content") or ""
    thinking = msg.get("thinking") or ""
    json_ok, code_ok = False, False
    try:
        obj = extract_json_object(content)
        json_ok = isinstance(obj, dict)
        code_ok = json_ok and isinstance(obj.get("mutated_code"), str) and bool(obj["mutated_code"].strip())
    except Exception:
        pass
    m.update(content_len=len(content), empty=not content.strip(), thinking_len=len(thinking),
             done_reason=resp.get("done_reason"), eval_count=resp.get("eval_count"),
             prompt_eval_count=resp.get("prompt_eval_count"), json_ok=json_ok, code_ok=code_ok,
             has_response=True)
    return m


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """rows: dicts with the raw-record keys + 'metrics'. Returns stats for this group."""
    ms = [r["metrics"] for r in rows]
    n = len(ms)
    responded = [m for m in ms if m["has_response"]]
    return {
        "n": n,
        "errors": sum(1 for m in ms if m["error"]),
        "empty": sum(1 for m in ms if m["empty"]),
        "json_ok": sum(1 for m in ms if m["json_ok"]),
        "code_ok": sum(1 for m in ms if m["code_ok"]),
        "mean_eval_count": _mean([m["eval_count"] for m in responded]),
        "mean_wall_s": _mean([m["wall_s"] for m in ms]),
        "done_reasons": dict(Counter(str(m["done_reason"]) for m in responded)),
        "thinking_returned": sum(1 for m in ms if m["thinking_len"] > 0),
        "thinking_only": sum(1 for m in ms if m["empty"] and m["thinking_len"] > 0),
        "empty_with_length_stop": sum(1 for m in ms if m["empty"] and m["done_reason"] == "length"),
    }


def load_raw(raw_path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            rec["metrics"] = compute_metrics(rec)
            rows.append(rec)
    return rows


def fisher_p(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test p for [[a,b],[c,d]]."""
    n1, n2, k = a + b, c + d, a + c
    total = n1 + n2

    def pmf(x: int) -> float:
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(total, k)

    lo, hi = max(0, k - n2), min(k, n1)
    p_obs = pmf(a)
    return min(1.0, sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p_obs + 1e-12))


def _fmt(x: float | None, nd: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def summarize(rows: list[dict[str, Any]]) -> str:
    """Markdown summary: per variant, per variant x problem, and a data-only interpretation."""
    by_v: dict[str, list] = defaultdict(list)
    by_vp: dict[tuple[str, str], list] = defaultdict(list)
    for r in rows:
        by_v[r["variant"]].append(r)
        by_vp[(r["variant"], r["problem"])].append(r)
    variants = sorted(by_v)
    problems = sorted({r["problem"] for r in rows})

    def line(label: str, a: dict) -> str:
        n = a["n"]
        return (f"| {label} | {n} | {a['empty']}/{n} | {a['json_ok']}/{n} | {a['code_ok']}/{n} | "
                f"{a['errors']} | {_fmt(a['mean_eval_count'], 0)} | {_fmt(a['mean_wall_s'])} | "
                f"{json.dumps(a['done_reasons'])} | {a['thinking_returned']}/{n} | {a['thinking_only']} |")

    head = ("| Group | calls | empty | JSON parses | non-empty mutated_code | HTTP/timeout errors | "
            "mean eval_count | mean wall s | done_reason | thinking text returned | empty but thinking present |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|")
    out = ["# Attacker empty-response diagnostics\n", f"Calls recorded: {len(rows)}\n",
           "## Per variant (all problems)\n", head]
    stats_v = {v: aggregate(by_v[v]) for v in variants}
    for v in variants:
        out.append(line(f"{v} {VARIANTS.get(v, '?')}", stats_v[v]))
    out += ["", "## Per variant and problem\n", head]
    stats_vp = {}
    for v in variants:
        for p in problems:
            if by_vp.get((v, p)):
                stats_vp[(v, p)] = aggregate(by_vp[(v, p)])
                out.append(line(f"{v} {VARIANTS.get(v, '?')} / {p}", stats_vp[(v, p)]))

    out += ["", "## What the data suggests (numbers only)\n"]
    base = stats_v.get("A")
    for v in variants:
        if v == "A" or base is None:
            continue
        s = stats_v[v]
        p = fisher_p(base["empty"], base["n"] - base["empty"], s["empty"], s["n"] - s["empty"])
        flag = "statistically distinguishable at p<0.05 (Fisher exact)" if p < 0.05 else \
            "NOT statistically meaningful at this sample size"
        out.append(f"- Variant {v} ({VARIANTS[v]}): empty {s['empty']}/{s['n']} vs baseline "
                   f"{base['empty']}/{base['n']}; usable mutated_code {s['code_ok']}/{s['n']} vs "
                   f"{base['code_ok']}/{base['n']}. Fisher p={p:.3f}: {flag}.")
    total_empty = sum(s["empty"] for s in stats_v.values())
    total_n = sum(s["n"] for s in stats_v.values())
    out.append(f"- Overall {total_empty}/{total_n} calls returned empty content; of these "
               f"{sum(s['thinking_only'] for s in stats_v.values())} carried thinking text and "
               f"{sum(s['empty_with_length_stop'] for s in stats_v.values())} stopped with done_reason=length.")
    if "A" in stats_v:
        worst = sorted(((stats_vp[("A", p)]["empty"] / stats_vp[("A", p)]["n"], p)
                        for p in problems if ("A", p) in stats_vp), reverse=True)
        out.append("- Baseline empty rate by problem: " +
                   ", ".join(f"{p} {r * 100:.0f}%" for r, p in worst) + ".")
    out.append("- Caveat: cells hold only a handful of calls each (typically 5). Per-problem and "
               "per-variant differences of 1-2 calls are within sampling noise; only treat a difference "
               "as real where the Fisher line above says so, and treat even those as hypotheses "
               "(variants were run sequentially, not interleaved, so server state/thermal drift is confounded).")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- runner
def build_memories(bundle: str | None, problem, window: int, k: int) -> list[str]:
    """Empty memory by default; with --memory-bundle, the final-state attacker retrieval for `problem`."""
    if not bundle:
        return []
    import shutil
    import tempfile

    from ares.memory.cognee_memory import CogneeMemoryManager

    tmp = Path(tempfile.mkdtemp(prefix="ares_diag_"))
    try:
        shutil.copy(bundle, tmp / "cognee_portable_graph.json")
        mgr = CogneeMemoryManager(store_dir=tmp, backend="local_graph", enable_native_cognee=False,
                                  in_context_window=window, top_k_memories=k, auto_export=False)
        return mgr.retrieve_attacker_memories(problem)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run(args: argparse.Namespace) -> Path:
    import httpx

    from ares.agents.attacker import AttackerAgent
    from ares.cli import load_game_config
    from ares.datasets.loader import load_problems

    cfg = load_game_config(None)
    llm_cfg = cfg.get("llm", {})
    att_cfg = llm_cfg.get("attacker_model", {})
    base_url = (args.base_url or att_cfg.get("base_url", "http://localhost:11434")).rstrip("/")
    timeout = float(args.timeout or llm_cfg.get("timeout_seconds", 60.0))
    num_ctx = int(args.num_ctx or llm_cfg.get("num_ctx", 8192))
    temperature = float(att_cfg.get("temperature", 0.7))
    ds = cfg.get("datasets", {}).get("self_play_dataset_path")
    ds = str(REPO_ROOT / ds) if ds and not Path(ds).is_absolute() else ds
    problems = {p.problem_id: p for p in load_problems(path=ds, exam=False)}
    sp = cfg.get("self_play", {})
    blind = bool(sp.get("blind_attacker", False)) if args.blind_attacker is None else args.blind_attacker
    # AttackerAgent.build_prompts is the exact repo prompt builder (no LLM client calls are made here)
    attacker = AttackerAgent(blind_mode=blind)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    variants = [v.strip().upper() for v in args.variants.split(",") if v.strip()]
    pids = [p.strip() for p in args.problems.split(",") if p.strip()]
    for pid in pids:
        if pid not in problems:
            raise SystemExit(f"Unknown problem id {pid}; available: {sorted(problems)}")
    out_dir = Path(args.out) if args.out else REPO_ROOT / "diagnostics" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    total = len(models) * len(variants) * len(pids) * args.repeats
    print(f"Plan: {len(models)} model(s) x {len(variants)} variant(s) x {len(pids)} problem(s) x "
          f"{args.repeats} repeats = {total} calls (~{total * 30 // 60}-{total * 40 // 60} min at 30-40 s/call). "
          f"timeout={timeout}s num_ctx={num_ctx} temp={temperature} blind={blind} "
          f"memory={'bundle' if args.memory_bundle else 'EMPTY'}. Output: {out_dir}", flush=True)

    prompts = {}
    for pid in pids:
        mems = build_memories(args.memory_bundle, problems[pid], int(sp.get("in_context_history_window", 6)),
                              int(cfg.get("memory", {}).get("top_k_memories", 4)))
        prompts[pid] = attacker.build_prompts(problems[pid], mems)
        print(f"  prompt {pid}: system {len(prompts[pid][0])} chars, user {len(prompts[pid][1])} chars, "
              f"{len(mems)} memories", flush=True)

    raw_path = out_dir / "raw.jsonl"
    done = 0
    t_start = time.time()
    try:
        with raw_path.open("a", encoding="utf-8") as fh:
            for model in models:
                for variant in variants:
                    for pid in pids:
                        sys_p, usr_p = prompts[pid]
                        for rep in range(1, args.repeats + 1):
                            payload = build_payload(variant, model, sys_p, usr_p, temperature, num_ctx)
                            rec: dict[str, Any] = {
                                "ts": datetime.now().isoformat(), "model": model, "variant": variant,
                                "problem": pid, "repeat": rep, "prompt_chars": len(sys_p) + len(usr_p),
                                "payload_options": payload["options"],
                                "payload_keys": sorted(k for k in payload if k != "messages"),
                            }
                            t0 = time.time()
                            try:
                                resp = httpx.post(f"{base_url}/api/chat", json=payload, timeout=timeout)
                                rec["http_status"] = resp.status_code
                                resp.raise_for_status()
                                rec["response"] = resp.json()
                            except Exception as exc:  # recorded, not fatal
                                rec["error"] = f"{type(exc).__name__}: {exc}"
                            rec["wall_s"] = round(time.time() - t0, 2)
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fh.flush()
                            done += 1
                            m = compute_metrics(rec)
                            print(f"[{done}/{total}] {model} {variant} {pid} #{rep}: {rec['wall_s']}s "
                                  f"len={m['content_len']} empty={m['empty']} think={m['thinking_len']} "
                                  f"done={m['done_reason']} eval={m['eval_count']} json={m['json_ok']} "
                                  f"code={m['code_ok']}" + (f" ERROR={m['error'][:60]}" if m["error"] else ""),
                                  flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted: summarising what was collected so far...", flush=True)
    print(f"Elapsed {(time.time() - t_start) / 60:.1f} min", flush=True)
    write_summary(out_dir)
    return out_dir


def write_summary(out_dir: Path) -> None:
    rows = load_raw(out_dir / "raw.jsonl")
    md = summarize(rows) if rows else "# No calls recorded\n"
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"Summary written to {out_dir / 'summary.md'}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="qwen3.5:9b")
    ap.add_argument("--variants", default="A,B,C,D,E,F")
    ap.add_argument("--problems", default="MLCQ-TD-001,MLCQ-TD-003,MLCQ-TD-006")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--summarize", default=None, help="Recompute summary.md from <dir>/raw.jsonl and exit")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--timeout", type=float, default=None, help="default: llm.timeout_seconds from config")
    ap.add_argument("--num-ctx", type=int, default=None, help="baseline num_ctx (default: config, 8192)")
    ap.add_argument("--blind-attacker", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--memory-bundle", default=None,
                    help="optional: inject attacker memories retrieved from this bundle (default: empty memory)")
    args = ap.parse_args(argv)
    if args.summarize:
        write_summary(Path(args.summarize))
        print((Path(args.summarize) / "summary.md").read_text(encoding="utf-8"))
        return 0
    out_dir = run(args)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
