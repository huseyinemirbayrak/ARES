#!/usr/bin/env python3
"""Paired bootstrap + exact McNemar report on ARES external exams (read-only, no LLM).

    uv run python scripts/bootstrap_report.py --runs on=outputs_mm_on_100 off=outputs_mm_off_100 \
        --compare-report reports/04_memory_mode_100/report_memory_on_vs_off.md --out bootstrap_report.md

For every run it pairs the FIRST and LAST exam in <folder>/external_exams.json problem by problem
(2 or 3 exams; a missing middle exam is fine) and reports, per metric, the change in percentage
points, a percentile bootstrap 95% interval (problems resampled with replacement) and the exact
McNemar p-value with gain/loss counts. With several runs it also reports the difference-in-differences
(run last - run first) - (control last - control first), bootstrapped over problems. The control is the
run named `off` if there is one, otherwise the last run given.

Only external_exams.json (and the optional --compare-report markdown) is read; the one file written
is --out.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

# (key, label in the report, per-problem field in external_exams.json, label in the 04 report table)
METRICS: list[tuple[str, str, str, str]] = [
    ("full_repair", "Tam onarım", "defender_repaired_all_5_tests", "Defender full repair (%)"),
    ("bug_detection", "Bug tespiti", "defender_bug_detected_correctly", "Defender bug detection (%)"),
    ("classification", "Sınıflandırma", "defender_classification_correct", "Defender classification (%)"),
    ("attacker_valid", "Attacker geçerli bug", "attacker_valid_subtle", "Attacker valid 1-2 broken (%)"),
]


# ----------------------------------------------------------------------------- statistics
def quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation quantile (same as numpy's default) of an already sorted list."""
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def bootstrap_ci(
    diffs: list[float], resamples: int, rng: random.Random, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of per-problem differences, in percentage points."""
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0
    means = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        means.append(100.0 * total / n)
    means.sort()
    alpha = (1.0 - level) / 2.0
    return quantile(means, alpha), quantile(means, 1.0 - alpha)


def mcnemar_exact(gains: int, losses: int) -> float:
    """Two-sided exact McNemar p-value (binomial test on the discordant pairs)."""
    n = gains + losses
    if n == 0:
        return 1.0
    k = min(gains, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def two_proportion_z_p(a: int, n: int, b: int, m: int) -> float:
    """Two-sided p of the unpaired two-proportion z-test (used only to check the 04 report)."""
    if n == 0 or m == 0:
        return 1.0
    p = (a + b) / (n + m)
    se = math.sqrt(p * (1 - p) * (1 / n + 1 / m))
    if se == 0:
        return 1.0
    z = (a / n - b / m) / se
    return 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))


def verdict(lo: float, hi: float) -> str:
    return "kanıtlanamadı" if lo <= 0.0 <= hi else "anlamlı"


def _rng(seed: int, *parts: str) -> random.Random:
    # A string seed is hashed deterministically (sha512), so results do not depend on run order
    return random.Random(f"{seed}:" + ":".join(parts))


# ----------------------------------------------------------------------------- loading
def load_exams(folder: Path) -> list[dict[str, Any]]:
    path = folder / "external_exams.json"
    if not path.exists():
        raise SystemExit(f"external_exams.json not found in {folder}")
    exams = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(exams, list) or len(exams) < 2:
        raise SystemExit(f"{path}: need at least 2 exams to compare, found {len(exams) if isinstance(exams, list) else 0}")
    return sorted(exams, key=lambda e: int(e["after_turn"]))


def _by_id(exam: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["problem_id"]: row for row in exam.get("per_problem_details", [])}


# ----------------------------------------------------------------------------- analysis
def analyze_run(name: str, folder: Path, seed: int, resamples: int) -> dict[str, Any]:
    exams = load_exams(folder)
    first, last = exams[0], exams[-1]
    f_rows, l_rows = _by_id(first), _by_id(last)
    ids = sorted(set(f_rows) & set(l_rows))
    metrics: dict[str, Any] = {}
    for key, label, field, _ in METRICS:
        x0 = [1 if f_rows[i].get(field) else 0 for i in ids]
        x1 = [1 if l_rows[i].get(field) else 0 for i in ids]
        diffs = [b - a for a, b in zip(x0, x1)]
        gains = sum(1 for d in diffs if d > 0)
        losses = sum(1 for d in diffs if d < 0)
        n = len(ids)
        lo, hi = bootstrap_ci(diffs, resamples, _rng(seed, name, key))
        metrics[key] = {
            "label": label,
            "first_pct": 100.0 * sum(x0) / n if n else 0.0,
            "last_pct": 100.0 * sum(x1) / n if n else 0.0,
            "first_count": sum(x0),
            "last_count": sum(x1),
            "diff_pct": 100.0 * sum(diffs) / n if n else 0.0,
            "ci": (lo, hi),
            "gains": gains,
            "losses": losses,
            "mcnemar_p": mcnemar_exact(gains, losses),
            "verdict": verdict(lo, hi),
            "x0": dict(zip(ids, x0)),
            "x1": dict(zip(ids, x1)),
        }
    return {
        "name": name,
        "folder": str(folder),
        "checkpoints": [int(e["after_turn"]) for e in exams],
        "first_turn": int(first["after_turn"]),
        "last_turn": int(last["after_turn"]),
        "n_paired": len(ids),
        "unpaired_ids": sorted(set(f_rows) ^ set(l_rows)),
        "metrics": metrics,
    }


def pick_control(runs: list[dict[str, Any]]) -> dict[str, Any]:
    for r in runs:
        if r["name"].lower() == "off":
            return r
    return runs[-1]


def diff_in_diff(
    treat: dict[str, Any], ctrl: dict[str, Any], seed: int, resamples: int
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, label, _, _ in METRICS:
        t, c = treat["metrics"][key], ctrl["metrics"][key]
        ids = sorted(set(t["x0"]) & set(c["x0"]))
        d = [(t["x1"][i] - t["x0"][i]) - (c["x1"][i] - c["x0"][i]) for i in ids]
        lo, hi = bootstrap_ci(d, resamples, _rng(seed, "did", treat["name"], ctrl["name"], key))
        n = len(ids)
        out[key] = {
            "label": label,
            "treat_diff": 100.0 * sum(t["x1"][i] - t["x0"][i] for i in ids) / n if n else 0.0,
            "ctrl_diff": 100.0 * sum(c["x1"][i] - c["x0"][i] for i in ids) / n if n else 0.0,
            "did": 100.0 * sum(d) / n if n else 0.0,
            "ci": (lo, hi),
            "n": n,
            "verdict": verdict(lo, hi),
        }
    return out


def analyze(runs: dict[str, Path], seed: int = 42, resamples: int = 10000) -> dict[str, Any]:
    results = [analyze_run(n, Path(f), seed, resamples) for n, f in runs.items()]
    dids: list[dict[str, Any]] = []
    if len(results) > 1:
        ctrl = pick_control(results)
        for r in results:
            if r is not ctrl:
                dids.append({"treat": r["name"], "ctrl": ctrl["name"], "metrics": diff_in_diff(r, ctrl, seed, resamples)})
    return {"seed": seed, "resamples": resamples, "runs": results, "did": dids}


# ----------------------------------------------------------------------------- 04 report check
def _num(cell: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", cell)
    return float(m.group()) if m and cell.strip() not in ("-", "") else None


def check_against_report(res: dict[str, Any], report_path: Path) -> tuple[list[list[str]], list[str], list[str]]:
    """Compare exam numbers in an existing ON vs OFF report with this analysis.

    Returns (rows, mismatches, notes). Rows: [item, report value, this script, status].
    """
    text = report_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    runs = {r["name"].upper(): r for r in res["runs"]}
    rows: list[list[str]] = []
    bad: list[str] = []
    notes: list[str] = []

    def add(item: str, rep: str, ours: str, ok: bool) -> None:
        rows.append([item, rep, ours, "uyumlu" if ok else "FARKLI"])
        if not ok:
            bad.append(f"{item}: raporda {rep}, bu analizde {ours}")

    # 1. Exam rates per checkpoint (section 3 table, header "| Metric | ON T0 | OFF T0 | ...")
    header_idx = next((i for i, ln in enumerate(lines) if ln.startswith("| Metric |") and " T0 " in ln), None)
    if header_idx is None:
        notes.append("Raporda sınav tablosu (`| Metric | ON T0 | ...`) bulunamadı; oranlar karşılaştırılmadı.")
    else:
        cols = [c.strip() for c in lines[header_idx].strip("|").split("|")]
        for ln in lines[header_idx + 2:]:
            if not ln.startswith("|"):
                break
            cells = [c.strip() for c in ln.strip("|").split("|")]
            metric = next((m for m in METRICS if m[3] == cells[0]), None)
            if metric is None:
                continue
            key = metric[0]
            for run_label, r in runs.items():
                for turn, pct, cnt in (
                    (r["first_turn"], r["metrics"][key]["first_pct"], r["metrics"][key]["first_count"]),
                    (r["last_turn"], r["metrics"][key]["last_pct"], r["metrics"][key]["last_count"]),
                ):
                    col = f"{run_label} T{turn}"
                    if col not in cols:
                        continue
                    rep = _num(cells[cols.index(col)])
                    if rep is None:
                        continue
                    add(f"{metric[1]} {col}", f"%{rep:.1f}", f"%{pct:.1f} ({cnt}/{r['n_paired']})", abs(rep - pct) < 0.05)

    # 2. Repair gains/losses ("| gained | 6 | 2 |" under "| Transition | Memory ON | Memory OFF |")
    t_idx = next((i for i, ln in enumerate(lines) if ln.startswith("| Transition |")), None)
    if t_idx is not None:
        cols = [c.strip() for c in lines[t_idx].strip("|").split("|")]
        for ln in lines[t_idx + 2:]:
            if not ln.startswith("|"):
                break
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if cells[0] not in ("gained", "regressed"):
                continue
            for run_label, r in runs.items():
                col = f"Memory {run_label}"
                if col not in cols:
                    continue
                rep = int(_num(cells[cols.index(col)]) or 0)
                m = r["metrics"]["full_repair"]
                ours = m["gains"] if cells[0] == "gained" else m["losses"]
                add(f"Tam onarım {cells[0]} ({run_label})", str(rep), str(ours), rep == ours)

    # 3. Exam p-value in the Turkish summary: unpaired z-test between modes at the last exam
    for ln in lines:
        if "Dış sınav" in ln and "tam onarım" in ln:
            m = re.search(r"([\d.]+)\s*\(T(\d+)'de (\d+)/(\d+) vs (\d+)/(\d+)\)", ln)
            if m and "ON" in runs and "OFF" in runs:
                p_rep = float(m.group(1))
                a, n, b, k = (int(m.group(j)) for j in range(3, 7))
                on_m, off_m = runs["ON"]["metrics"]["full_repair"], runs["OFF"]["metrics"]["full_repair"]
                ours_counts = (on_m["last_count"], runs["ON"]["n_paired"], off_m["last_count"], runs["OFF"]["n_paired"])
                add("Son sınav tam onarım sayıları (ON vs OFF)", f"{a}/{n} vs {b}/{k}",
                    f"{ours_counts[0]}/{ours_counts[1]} vs {ours_counts[2]}/{ours_counts[3]}", (a, n, b, k) == ours_counts)
                p_ours = two_proportion_z_p(*ours_counts)
                add("Son sınav tam onarım p (eşleştirilmemiş iki oran z-testi, ON vs OFF)", f"{p_rep:.2f}",
                    f"{p_ours:.2f}", abs(p_ours - p_rep) < 0.006)
                notes.append(
                    "Rapordaki sınav p-değeri (≈0.26) modlar arası, eşleştirilmemiş iki oran z-testidir; buradaki "
                    "McNemar p-değerleri ise aynı koşunun ilk ve son sınavını eşleştirir. Farklı sorular oldukları için "
                    "doğrudan karşılaştırılmadı; z-testi aynı sayılarla yeniden hesaplanıp kontrol edildi. "
                    "Modlar arası sorunun eşleştirilmiş karşılığı fark-farkı aralığıdır."
                )
            break
    if re.search(r"p≈0\.0006|0\.0006", text):
        notes.append(
            "Rapordaki diğer p-değerleri (0.0006, 0.011, 0.07, 0.02, 0.49) arena öz-oyun turlarından "
            "(self_play_turns.jsonl) hesaplanmıştır; bu script yalnızca external_exams.json okuduğu için onları kontrol etmez."
        )
    return rows, bad, notes


# ----------------------------------------------------------------------------- rendering
def _f(x: float) -> str:
    return f"{x:+.1f}"


def render_markdown(res: dict[str, Any], compare_report: Path | None = None) -> tuple[str, list[str]]:
    L: list[str] = []
    L.append("# ARES dış sınav: eşleştirilmiş bootstrap ve McNemar raporu\n")
    L.append(
        f"Yöntem: her koşunun İLK ve SON sınavı problem bazında eşleştirildi. Fark = son − ilk (yüzde puan). "
        f"%95 aralık: problemler yerine konarak yeniden örneklenen yüzdelik bootstrap "
        f"({res['resamples']} örnek, seed={res['seed']}). McNemar: kesin (binom) iki yönlü test, "
        f"kazanç = 0→1, kayıp = 1→0 olan problemler. Aralık sıfırı içeriyorsa \"kanıtlanamadı\", "
        f"içermiyorsa \"anlamlı\".\n"
    )
    L.append("## Kullanılan sınav checkpoint'leri\n")
    L.append("| Koşu | Klasör | Mevcut sınavlar (tur) | Kullanılan: ilk → son | Eşleşen problem |\n|---|---|---|---|---|")
    all_turns = sorted({t for r in res["runs"] for t in r["checkpoints"]})
    for r in res["runs"]:
        missing = [t for t in all_turns if t not in r["checkpoints"] and r["first_turn"] < t < r["last_turn"]]
        miss = f" (T{', T'.join(map(str, missing))} yok)" if missing else ""
        L.append(
            f"| {r['name']} | `{r['folder']}` | {', '.join(f'T{t}' for t in r['checkpoints'])}{miss} | "
            f"T{r['first_turn']} → T{r['last_turn']} | {r['n_paired']} |"
        )
        if r["unpaired_ids"]:
            L.append(f"\n{r['name']}: yalnızca bir sınavda olan {len(r['unpaired_ids'])} problem dışarıda bırakıldı.\n")
    L.append("\nAra sınavlar kullanılmaz; yalnızca ilk ve son sınav karşılaştırılır.\n")

    for r in res["runs"]:
        L.append(f"## Koşu `{r['name']}`: T{r['first_turn']} → T{r['last_turn']}\n")
        L.append("| Metrik | İlk | Son | Fark (puan) | %95 aralık | Kazanç / kayıp | McNemar p | Sonuç |\n|---|---|---|---|---|---|---|---|")
        for key, label, _, _ in METRICS:
            m = r["metrics"][key]
            n = r["n_paired"]
            L.append(
                f"| {label} | %{m['first_pct']:.1f} ({m['first_count']}/{n}) | %{m['last_pct']:.1f} ({m['last_count']}/{n}) | "
                f"{_f(m['diff_pct'])} | [{_f(m['ci'][0])}, {_f(m['ci'][1])}] | {m['gains']} / {m['losses']} | "
                f"{m['mcnemar_p']:.3f} | {m['verdict']} |"
            )
        L.append("")

    for d in res["did"]:
        L.append(f"## Fark-farkı: (`{d['treat']}` son − ilk) − (`{d['ctrl']}` son − ilk)\n")
        L.append(
            "Her problem için d = (tedavi son − tedavi ilk) − (kontrol son − kontrol ilk); ortalaması ve "
            "problemler üzerinden bootstrap aralığı. McNemar burada uygulanmaz.\n"
        )
        L.append(f"| Metrik | `{d['treat']}` fark | `{d['ctrl']}` fark | Fark-farkı | %95 aralık | Sonuç |\n|---|---|---|---|---|---|")
        for key, label, _, _ in METRICS:
            m = d["metrics"][key]
            L.append(
                f"| {label} | {_f(m['treat_diff'])} | {_f(m['ctrl_diff'])} | {_f(m['did'])} | "
                f"[{_f(m['ci'][0])}, {_f(m['ci'][1])}] | {m['verdict']} |"
            )
        L.append("")

    mismatches: list[str] = []
    if compare_report is not None:
        rows, mismatches, notes = check_against_report(res, compare_report)
        L.append(f"## Mevcut raporla karşılaştırma (`{compare_report}`)\n")
        if rows:
            L.append("| Kalem | Raporda | Bu analiz | Durum |\n|---|---|---|---|")
            L.extend(f"| {' | '.join(row)} |" for row in rows)
            L.append("")
        for note in notes:
            L.append(f"- {note}")
        if not mismatches:
            L.append("\nKarşılaştırılan tüm sınav sayıları ve p-değerleri mevcut raporla uyumlu.\n")
        else:
            L.append("\n## TUTARSIZLIK\n")
            L.extend(f"- {b}" for b in mismatches)
            L.append("")
    return "\n".join(L) + "\n", mismatches


# ----------------------------------------------------------------------------- CLI
def parse_runs(pairs: list[str]) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    for p in pairs:
        if "=" not in p:
            raise SystemExit(f"--runs expects name=folder pairs, got {p!r}")
        name, folder = p.split("=", 1)
        if not name or name in runs:
            raise SystemExit(f"--runs: empty or duplicate run name {name!r}")
        runs[name] = Path(folder)
    return runs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="name=folder pairs, e.g. on=outputs_mm_on_100 off=outputs_mm_off_100")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--out", default="bootstrap_report.md")
    ap.add_argument("--compare-report", default=None, help="Existing ON vs OFF markdown report to check numbers against")
    args = ap.parse_args(argv)
    if args.resamples < 1:
        raise SystemExit("--resamples must be >= 1")

    res = analyze(parse_runs(args.runs), seed=args.seed, resamples=args.resamples)
    md, mismatches = render_markdown(res, Path(args.compare_report) if args.compare_report else None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"Report written to {out}")
    if mismatches:
        print(f"TUTARSIZLIK: {len(mismatches)} item(s) differ from {args.compare_report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
