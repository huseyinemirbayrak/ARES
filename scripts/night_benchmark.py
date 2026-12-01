"""Overnight ARES benchmark: run every local Ollama model one after another and write per-model reports.

Usage (normally started by a one-shot Windows scheduled task):
    .venv\\Scripts\\python.exe scripts\\night_benchmark.py --start-at 00:00

What it does, with no human input needed:
  * waits until --start-at (next occurrence), keeping Windows awake the whole time
  * makes sure `ollama serve` is reachable (starts it if needed, restarts it if it dies)
  * runs each model as both Attacker and Defender for --turns turns, fresh memory each
  * writes outputs/<run>/<slug>/... per model and outputs/<run>/reports/*.md
  * keeps outputs/<run>/night_status.json updated so progress is visible at any time
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
import traceback
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
OLLAMA_URL = "http://localhost:11434"
OLLAMA_EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
DEFAULT_MODELS = ["qwen2.5-coder:7b", "llama3.1:8b", "qwen3:8b", "qwen3.5:9b"]
PREVIOUS_RUN = ROOT / "outputs" / "llm_full_68"

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# ----------------------------------------------------------------------------- helpers
def slugify(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def keep_awake(on: bool) -> None:
    try:
        flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


class Runner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.run_dir = ROOT / "outputs" / args.run_name
        self.mem_root = ROOT / "memory_store" / args.run_name
        self.gen_root = ROOT / "generated_datasets" / args.run_name
        self.reports = self.run_dir / "reports"
        self.reports.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / "night_runner.log"
        self.status_path = self.run_dir / "night_status.json"
        self.status: dict[str, Any] = {
            "run_name": args.run_name,
            "pid": os.getpid(),
            "state": "created",
            "start_at": None,
            "settings": {
                "models": args.models,
                "turns": args.turns,
                "exam_interval": args.exam_interval,
                "num_ctx": args.num_ctx,
                "llm_timeout": args.llm_timeout,
                "dataset": args.dataset,
                "max_hours_per_model": args.max_hours_per_model,
                "fresh_memory": True,
                "memory_backend": "local_graph",
            },
            "models": {},
        }

    # -- logging / status
    def log(self, msg: str) -> None:
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        if sys.stdout is not None:  # None under pythonw.exe
            try:
                print(line, flush=True)
            except Exception:
                pass
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save_status(self) -> None:
        self.status["updated_at"] = datetime.now().isoformat(timespec="seconds")
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.status_path)

    # -- ollama
    def ollama_up(self) -> bool:
        try:
            with urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=5) as r:
                return r.status == 200
        except Exception:
            return False

    def ensure_ollama(self) -> bool:
        if self.ollama_up():
            return True
        self.log("Ollama not reachable; starting `ollama serve`")
        try:
            subprocess.Popen(
                [str(OLLAMA_EXE), "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS,
            )
        except Exception as exc:
            self.log(f"Could not start ollama: {exc}")
        for _ in range(120):
            if self.ollama_up():
                self.log("Ollama is up")
                return True
            time.sleep(1)
        self.log("Ollama still not reachable after 120 s")
        return False

    def ollama_post(self, path: str, body: dict[str, Any], timeout: float = 600) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{OLLAMA_URL}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def unload_all(self) -> None:
        try:
            with urllib.request.urlopen(f"{OLLAMA_URL}/api/ps", timeout=10) as r:
                loaded = json.loads(r.read()).get("models", [])
            for m in loaded:
                self.ollama_post("/api/generate", {"model": m["name"], "keep_alive": 0}, timeout=60)
        except Exception as exc:
            self.log(f"unload warning: {exc}")

    def warm_up(self, model: str) -> dict[str, Any]:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": 'Reply with JSON {"ok": true}'}],
            "stream": False,
            "format": "json",
            "options": {"num_ctx": self.args.num_ctx, "num_predict": 16},
        }
        if model.startswith("qwen3"):
            body["think"] = False
        t = time.time()
        self.ollama_post("/api/chat", body, timeout=900)
        info: dict[str, Any] = {"load_seconds": round(time.time() - t, 1)}
        try:
            with urllib.request.urlopen(f"{OLLAMA_URL}/api/ps", timeout=10) as r:
                for m in json.loads(r.read()).get("models", []):
                    if m.get("name") == model or m.get("model") == model:
                        info["size_gb"] = round(m.get("size", 0) / 1e9, 2)
                        info["vram_gb"] = round(m.get("size_vram", 0) / 1e9, 2)
        except Exception:
            pass
        return info

    # -- one model
    def run_model(self, model: str) -> None:
        slug = slugify(model)
        out_dir = self.run_dir / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        st = self.status["models"].setdefault(model, {"slug": slug})
        st.update({"state": "starting", "started_at": datetime.now().isoformat(timespec="seconds")})
        self.save_status()

        attempts = 0
        while True:
            attempts += 1
            if not self.ensure_ollama():
                st.update({"state": "failed", "error": "ollama not reachable"})
                break
            self.unload_all()
            try:
                st["warm_up"] = self.warm_up(model)
                self.log(f"{model}: warm-up {st['warm_up']}")
            except Exception as exc:
                self.log(f"{model}: warm-up failed: {exc}")
                st["warm_up_error"] = str(exc)

            cmd = [
                str(PYTHON), str(ROOT / "run_ares.py"),
                "--turns", str(self.args.turns),
                "--exam-interval", str(self.args.exam_interval),
                "--dataset", self.args.dataset,
                "--llm-mode", "ollama",
                "--attacker-model", model,
                "--defender-model", model,
                "--num-ctx", str(self.args.num_ctx),
                "--llm-timeout", str(self.args.llm_timeout),
                "--memory-backend", "local_graph",
                "--fresh-memory",
                "--memory-dir", str(self.mem_root / slug),
                "--output-dir", str(out_dir),
                "--generated-dataset-dir", str(self.gen_root / slug),
            ]
            st.update({"state": "running", "attempt": attempts, "command": cmd})
            self.save_status()
            self.log(f"{model}: running attempt {attempts}")
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", COLUMNS="160")
            t0 = time.time()
            timed_out = False
            with open(out_dir / "run_console.log", "a", encoding="utf-8") as logf:
                logf.write(f"\n===== attempt {attempts} at {datetime.now():%Y-%m-%d %H:%M:%S} =====\n")
                logf.flush()
                proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT, env=env,
                                        creationflags=NO_WINDOW)
                limit = self.args.max_hours_per_model * 3600
                while proc.poll() is None:
                    time.sleep(30)
                    elapsed = time.time() - t0
                    st["elapsed_minutes"] = round(elapsed / 60, 1)
                    st["turns_done"] = self._turns_done(out_dir)
                    if not self.ollama_up():
                        st["ollama_down_seen"] = st.get("ollama_down_seen", 0) + 1
                        self.ensure_ollama()
                    self.save_status()
                    if elapsed > limit:
                        timed_out = True
                        self.log(f"{model}: exceeded {self.args.max_hours_per_model} h, stopping it")
                        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                                       creationflags=NO_WINDOW)
                        proc.wait(60)
                        break
            rc = proc.returncode
            elapsed = round(time.time() - t0, 1)
            st.update({"return_code": rc, "elapsed_seconds": elapsed, "timed_out": timed_out,
                       "turns_done": self._turns_done(out_dir)})
            self.log(f"{model}: finished rc={rc} in {elapsed/60:.1f} min (timed_out={timed_out})")
            # Early crash (e.g. Ollama died during start-up): restart Ollama and retry once
            if rc != 0 and not timed_out and elapsed < 900 and attempts < 2:
                self.log(f"{model}: early failure, retrying once")
                continue
            break

        meta = {
            "model": model, "slug": slug, "turns": self.args.turns,
            "exam_interval": self.args.exam_interval, "num_ctx": self.args.num_ctx,
            "timeout_seconds": self.args.llm_timeout, "return_code": st.get("return_code"),
            "elapsed_seconds": st.get("elapsed_seconds"), "timed_out": st.get("timed_out"),
            "attempts": attempts, "warm_up": st.get("warm_up"),
        }
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        ok = st.get("return_code") == 0 and (out_dir / "scoreboard_summary.json").exists()
        st["state"] = "done" if ok else ("timed_out" if st.get("timed_out") else "failed")
        st["finished_at"] = datetime.now().isoformat(timespec="seconds")
        try:
            path = write_model_report(model, out_dir, self.reports, meta)
            st["report"] = str(path)
        except Exception:
            st["report_error"] = traceback.format_exc()[-1500:]
            self.log(f"{model}: report failed\n{st['report_error']}")
        self.unload_all()
        self.save_status()

    @staticmethod
    def _turns_done(out_dir: Path) -> int:
        # ARES writes self_play_turns.jsonl only at the end, so count the live console turn lines
        return len(_console_turns(out_dir))

    # -- main
    def wait_until_start(self) -> None:
        if not self.args.start_at:
            return
        hh, mm = (int(x) for x in self.args.start_at.split(":"))
        now = datetime.now()
        target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if target <= now and now - target > timedelta(hours=6):
            target += timedelta(days=1)  # more than 6 h late: that start time means tomorrow
        self.status.update({"state": "waiting", "start_at": target.isoformat(timespec="seconds")})
        self.save_status()
        self.log(f"Waiting until {target:%Y-%m-%d %H:%M} (keeping PC awake)")
        while datetime.now() < target:
            keep_awake(True)
            time.sleep(min(60, max(1, (target - datetime.now()).total_seconds())))

    def run(self) -> int:
        keep_awake(True)
        try:
            self.wait_until_start()
            self.status["state"] = "running"
            self.status["started_at"] = datetime.now().isoformat(timespec="seconds")
            self.save_status()
            self.log(f"Night benchmark started: {self.args.models}")
            for model in self.args.models:
                try:
                    self.run_model(model)
                except Exception:
                    err = traceback.format_exc()
                    self.log(f"{model}: runner error\n{err}")
                    self.status["models"].setdefault(model, {})["runner_error"] = err[-1500:]
                    self.save_status()
            try:
                path = write_comparison_report(self.args.models, self.run_dir, self.reports, self.status)
                self.status["comparison_report"] = str(path)
            except Exception:
                self.status["comparison_report_error"] = traceback.format_exc()[-1500:]
            self.status["state"] = "finished"
            self.status["finished_at"] = datetime.now().isoformat(timespec="seconds")
            self.save_status()
            self.log("Night benchmark finished")
            return 0
        finally:
            keep_awake(False)


# ----------------------------------------------------------------------------- reports
def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _f(v: Any, pct: bool = True) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, (int, float)):
        return f"%{v:.2f}" if pct else (f"{v:.2f}" if isinstance(v, float) else str(v))
    return str(v)


def _d(new: Any, old: Any) -> str:
    if isinstance(new, (int, float)) and isinstance(old, (int, float)):
        d = new - old
        return f"{d:+.2f}"
    return "—"


def _count_log(out_dir: Path) -> dict[str, int]:
    text = ""
    try:
        text = (out_dir / "run_console.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass
    return {
        "http_400_lines": len(re.findall(r"400 Bad Request|HTTP 400", text)),
        "llm_call_failed_lines": len(re.findall(r"call failed", text)),
        "timeout_lines": len(re.findall(r"ReadTimeout|TimeoutException|timed out", text)),
        "static_validation_failures": len(re.findall(r"failed static validation", text)),
        "traceback_lines": len(re.findall(r"Traceback \(most recent call last\)", text)),
    }


_TURN_RE = re.compile(
    r"Turn\s+(\d+)\s+(\S+)\s*\|\s*broken=(\d+)/(\d+)\s+repaired=(\S+)\s*\|\s*winner=(\w+)"
)


def _console_turns(out_dir: Path) -> list[dict[str, Any]]:
    """Turn lines printed live by the CLI (the only per-turn record before the run ends)."""
    try:
        text = (out_dir / "run_console.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    text = text.split("===== attempt")[-1]  # only the last attempt counts
    seen: dict[int, dict[str, Any]] = {}
    for m in _TURN_RE.finditer(text):
        seen[int(m.group(1))] = {
            "turn": int(m.group(1)), "problem_id": m.group(2), "broken": int(m.group(3)),
            "total": int(m.group(4)), "repaired": m.group(5), "winner": m.group(6).lower(),
        }
    return [seen[k] for k in sorted(seen)]


def _arena(out_dir: Path) -> dict[str, Any]:
    sb = _load(out_dir / "scoreboard_summary.json") or {}
    spm = sb.get("self_play_metrics", {}) or {}
    turns = []
    p = out_dir / "self_play_turns.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    turns.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return {"sb": sb, "spm": spm, "turns": turns}


def write_model_report(model: str, out_dir: Path, reports: Path, meta: dict[str, Any]) -> Path:
    slug = slugify(model)
    a = _arena(out_dir)
    sb, spm = a["sb"], a["spm"]
    exams = _load(out_dir / "external_exams.json") or []
    mem = _load(out_dir / "memory_learning_report.json") or {}
    prev_dir = PREVIOUS_RUN / slug
    prev_sb = _load(prev_dir / "scoreboard_summary.json") or {}
    prev_spm = prev_sb.get("self_play_metrics", {}) or {}
    prev_exams = _load(prev_dir / "external_exams.json") or []
    prev_meta = _load(prev_dir / "run_meta.json") or {}
    logc = _count_log(out_dir)

    L: list[str] = []
    L.append(f"# ARES Gece Koşusu — {model}\n")
    status = "tamamlandı" if meta.get("return_code") == 0 else (
        "zaman sınırında durduruldu" if meta.get("timed_out") else f"hata (rc={meta.get('return_code')})")
    el = meta.get("elapsed_seconds") or 0
    L.append(f"- Durum: **{status}**, süre {el/60:.0f} dk, deneme {meta.get('attempts')}")
    L.append(f"- Ayarlar: {meta.get('turns')} tur, sınav her {meta.get('exam_interval')} turda, "
             f"num_ctx={meta.get('num_ctx')}, LLM zaman aşımı {meta.get('timeout_seconds')} sn, "
             f"sıfırdan hafıza, local_graph")
    wu = meta.get("warm_up") or {}
    if wu:
        L.append(f"- Model yükleme: {wu.get('load_seconds')} sn, toplam {wu.get('size_gb')} GB, "
                 f"ekran kartında {wu.get('vram_gb')} GB")
    L.append(f"- Ham dosyalar: `{out_dir.relative_to(ROOT)}`\n")

    if not sb:
        ct = _console_turns(out_dir)
        L.append("> scoreboard_summary.json yok; koşu tamamlanmadı. Aşağıdaki kısmi özet konsol "
                 "çıktısından çıkarıldı (sınav ve hafıza sonuçları bu durumda yazılmamış olur).\n")
        if ct:
            w: dict[str, int] = {}
            for t in ct:
                w[t["winner"]] = w.get(t["winner"], 0) + 1
            L.append(f"- Tamamlanan tur: {len(ct)} (son: Tur {ct[-1]['turn']})")
            L.append("- Kazanan dağılımı: " + ", ".join(f"{k}={n}" for k, n in sorted(w.items())))
            valid = sum(1 for t in ct if 1 <= t["broken"] <= 2)
            L.append(f"- 1-2 test kıran (geçerli) saldırı: {valid} (%{100.0 * valid / len(ct):.2f})\n")

    # Arena
    total = sb.get("total_turns") or len(a["turns"])
    L.append("## Arena (self-play)\n")
    L.append("| Ölçüt | Bu gece | Önceki koşu | Fark |")
    L.append("| :--- | ---: | ---: | ---: |")
    rows = [
        ("Toplam tur", sb.get("total_turns"), prev_sb.get("total_turns"), False),
        ("Attacker kazandı", sb.get("attacker_wins"), prev_sb.get("attacker_wins"), False),
        ("Defender kazandı", sb.get("defender_wins"), prev_sb.get("defender_wins"), False),
        ("Berabere", sb.get("draws"), prev_sb.get("draws"), False),
        ("Hakem kapısında reddedilen saldırı", sb.get("rejected_attacks"), None, False),
        ("Attacker LLM hatası (cevap yok)", sb.get("attacker_llm_failures"), None, False),
        ("Defender'a giden tur", sb.get("defended_turns"), None, False),
        ("Final ELO Attacker", sb.get("attacker_final_elo"), prev_sb.get("attacker_final_elo"), False),
        ("Final ELO Defender", sb.get("defender_final_elo"), prev_sb.get("defender_final_elo"), False),
        ("Geçerli saldırı oranı", spm.get("valid_subtle_attack_rate_pct"),
         prev_spm.get("valid_subtle_attack_rate_pct"), True),
        ("Defender tam onarım (Defender'a giden turlarda)",
         spm.get("defender_full_repair_rate_on_defended_pct"), prev_spm.get("defender_full_repair_rate_pct"), True),
        ("Defender sınıflandırma (Defender'a giden turlarda)",
         spm.get("defender_classification_accuracy_on_defended_pct"),
         prev_spm.get("defender_classification_accuracy_pct"), True),
    ]
    for name, new, old, pct in rows:
        L.append(f"| {name} | {_f(new, pct)} | {_f(old, pct)} | {_d(new, old)} |")
    L.append("")
    L.append("Not: Önceki koşuda hakem kapısı yoktu, Defender her turu görüyordu. Defender oranları bu "
             "yüzden birebir aynı şeyi ölçmüyor; bu gecekiler sadece geçerli saldırılardan hesaplandı.\n")

    if a["turns"]:
        winners: dict[str, int] = {}
        validity: dict[str, int] = {}
        for t in a["turns"]:
            v = t.get("referee_verdict") or t.get("verdict") or {}
            winners[str(v.get("winner"))] = winners.get(str(v.get("winner")), 0) + 1
            av = v.get("attack_validity")
            if av:
                validity[av] = validity.get(av, 0) + 1
        if validity:
            L.append("Saldırı geçerlilik dağılımı: " + ", ".join(f"{k}={n}" for k, n in sorted(validity.items())) + "\n")

    # Exams
    L.append("## Ana sınav (6 bozuk problem + temiz kontroller)\n")
    L.append("| Sınav | Tam onarım | Bug tespiti | Sınıflandırma | Test geçme | Temiz kontrol geçme | Yanlış alarm | Attacker geçerli |")
    L.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for e in exams:
        L.append(f"| Tur {e.get('after_turn')} | {_f(e.get('defender_full_repair_rate'))} | "
                 f"{_f(e.get('defender_bug_detection_rate'))} | {_f(e.get('defender_classification_accuracy'))} | "
                 f"{_f(e.get('defender_avg_test_pass_rate'))} | {_f(e.get('defender_clean_control_pass_rate'))} | "
                 f"{_f(e.get('defender_false_positive_rate'))} | {_f(e.get('attacker_valid_subtle_rate'))} |")
    L.append("")
    if exams:
        first, last = exams[0], exams[-1]
        L.append("| Tur 0 → son sınav farkı | Bu gece | Önceki koşu |")
        L.append("| :--- | ---: | ---: |")
        for key, label in [
            ("defender_full_repair_rate", "Tam onarım"),
            ("defender_bug_detection_rate", "Bug tespiti"),
            ("defender_classification_accuracy", "Sınıflandırma"),
            ("defender_avg_test_pass_rate", "Test geçme"),
            ("defender_false_positive_rate", "Yanlış alarm (düşük iyi)"),
            ("attacker_valid_subtle_rate", "Attacker geçerli saldırı"),
        ]:
            old = _d(prev_exams[-1].get(key), prev_exams[0].get(key)) if len(prev_exams) >= 2 else "—"
            L.append(f"| {label} | {_d(last.get(key), first.get(key))} | {old} |")
        L.append("")
        L.append("Not: Sınav 6 problemden oluşuyor, bir problem %16.67 demek. Küçük farklar gürültü olabilir.\n")

    # Memory
    L.append("## Hafıza: ne öğrendi\n")
    if mem:
        tot = mem.get("totals", {})
        att = mem.get("attacker", {})
        dfd = mem.get("defender", {})
        hl = mem.get("health", {})
        L.append(f"- Bölüm (episode): {tot.get('episodes')}, bilgi grafiği {tot.get('knowledge_graph_nodes')} düğüm / "
                 f"{tot.get('knowledge_graph_edges')} kenar")
        L.append(f"- Attacker sonuç dağılımı: {att.get('episodes_by_outcome')}")
        L.append(f"- Defender'ın kullanabildiği ders: {dfd.get('usable_lesson_episodes')} "
                 f"(doğrulanmış onarım {dfd.get('verified_repair_lessons')}, başarısız onarım {dfd.get('failed_repair_lessons')})")
        L.append(f"- Defender'dan dışlanan bölümler: {dfd.get('excluded_episodes')}")
        L.append(f"- En büyük prompt: {hl.get('max_prompt_chars')} karakter (~{hl.get('max_prompt_tokens_estimate')} token tahmini)")
        for w in hl.get("warnings", []):
            L.append(f"- Uyarı: {w}")
        L.append(f"- Tam rapor: `{(out_dir / 'memory_learning_report.json').relative_to(ROOT)}`")
    else:
        L.append("memory_learning_report.json bulunamadı.")
    L.append("")

    L.append("## Log taraması\n")
    L.append(f"- HTTP 400 satırı (genelde prompt bağlam penceresine sığmadı): {logc['http_400_lines']}")
    L.append(f"- LLM çağrısı başarısız satırı: {logc['llm_call_failed_lines']}")
    L.append(f"- Zaman aşımı satırı: {logc['timeout_lines']}")
    L.append(f"- Attacker statik doğrulama hatası (kod değişmedi vb.): {logc['static_validation_failures']}")
    L.append(f"- Traceback: {logc['traceback_lines']}")
    if prev_meta:
        L.append(f"- Önceki koşu: num_ctx={prev_meta.get('num_ctx')}, süre {(prev_meta.get('elapsed_seconds') or 0)/60:.0f} dk")
    L.append("")

    path = reports / f"report_night_{slug}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def write_comparison_report(models: list[str], run_dir: Path, reports: Path, status: dict[str, Any]) -> Path:
    L = [f"# ARES Gece Koşusu — {len(models)} model karşılaştırması\n"]
    st = status.get("settings", {})
    L.append(f"Ayarlar: {st.get('turns')} tur, sınav her {st.get('exam_interval')} turda, num_ctx={st.get('num_ctx')}, "
             f"sıfırdan hafıza, hakem kapısı açık. Başlangıç {status.get('started_at')}.\n")
    L.append("## Arena\n")
    L.append("| Model | Durum | Süre | A/D/Ber/Red | Geçerli saldırı | LLM hatası | Defender onarım* | Sınıflandırma* | ELO A/D |")
    L.append("| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |")
    exam_rows = []
    for m in models:
        slug = slugify(m)
        out = run_dir / slug
        sb = _load(out / "scoreboard_summary.json") or {}
        spm = sb.get("self_play_metrics", {}) or {}
        ms = status.get("models", {}).get(m, {})
        el = (ms.get("elapsed_seconds") or 0) / 60
        L.append(
            f"| {m} | {ms.get('state', '?')} | {el:.0f} dk | {sb.get('attacker_wins', '-')}/{sb.get('defender_wins', '-')}/"
            f"{sb.get('draws', '-')}/{sb.get('rejected_attacks', '-')} | {_f(spm.get('valid_subtle_attack_rate_pct'))} | "
            f"{sb.get('attacker_llm_failures', '-')} | {_f(spm.get('defender_full_repair_rate_on_defended_pct'))} | "
            f"{_f(spm.get('defender_classification_accuracy_on_defended_pct'))} | "
            f"{_f(sb.get('attacker_final_elo'), False)} / {_f(sb.get('defender_final_elo'), False)} |"
        )
        exams = _load(out / "external_exams.json") or []
        if exams:
            f0, fl = exams[0], exams[-1]
            exam_rows.append(
                f"| {m} | {_f(f0.get('defender_full_repair_rate'))} | {_f(fl.get('defender_full_repair_rate'))} | "
                f"{_d(fl.get('defender_full_repair_rate'), f0.get('defender_full_repair_rate'))} | "
                f"{_d(fl.get('defender_bug_detection_rate'), f0.get('defender_bug_detection_rate'))} | "
                f"{_f(f0.get('defender_false_positive_rate'))} → {_f(fl.get('defender_false_positive_rate'))} |"
            )
    L.append("\n*Sadece Defender'a giden (hakem kapısını geçen) turlarda.\n")
    L.append("## Ana sınav: ilk → son\n")
    L.append("| Model | Tam onarım ilk | Tam onarım son | Fark | Bug tespiti farkı | Yanlış alarm ilk → son |")
    L.append("| :--- | ---: | ---: | ---: | ---: | :--- |")
    L.extend(exam_rows or ["| (sınav sonucu yok) | | | | | |"])
    L.append("")
    L.append("Model raporları: " + " · ".join(f"[{m}](report_night_{slugify(m)}.md)" for m in models) + "\n")
    path = reports / "report_night_comparison.md"
    path.write_text("\n".join(L), encoding="utf-8")
    (reports / "night_summary.json").write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------- entry
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-at", default=None, help="HH:MM local time to start (next occurrence)")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--turns", type=int, default=68)
    ap.add_argument("--exam-interval", type=int, default=34)
    ap.add_argument("--num-ctx", type=int, default=6144)
    ap.add_argument("--llm-timeout", type=float, default=240)
    ap.add_argument("--max-hours-per-model", type=float, default=6.5)
    ap.add_argument("--dataset", default=str(PREVIOUS_RUN / "all_68_arena_problems.json"))
    ap.add_argument("--run-name", default=f"night_{datetime.now():%Y%m%d}")
    ap.add_argument("--report-only", action="store_true", help="Only rebuild reports from existing outputs")
    args = ap.parse_args()
    runner = Runner(args)
    if args.report_only:
        old = _load(runner.status_path) or runner.status
        for m in args.models:
            out = runner.run_dir / slugify(m)
            meta = _load(out / "run_meta.json") or {}
            if meta:
                write_model_report(m, out, runner.reports, meta)
        write_comparison_report(args.models, runner.run_dir, runner.reports, old)
        return 0
    return runner.run()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        crash = ROOT / "outputs" / "night_runner_crash.log"
        with open(crash, "a", encoding="utf-8") as f:
            f.write(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}]\n{traceback.format_exc()}")
        raise
