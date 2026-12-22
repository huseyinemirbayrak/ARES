# ARES: Adversarial Self-Play for Software Analysis

**ARES**, yazılım analizi, teknik borç (technical debt) tespiti ve otomatik kod onarımı için geliştirilmiş açık kaynaklı, **Tak-Çıkar (Plug-and-Play)** bir **Adversarial Self-Play (Çekişmeli Öz-Oyun)** altyapısıdır.

---

## Temel Mimari (Core Architecture)

1. **5 Bölümlü Yapılandırılmış Prompt Sistemi (`StructuredPromptConfig`)**:
   - Attacker ve Defender ajanları YAML üzerinden parametre kontrollü 5 bölümlü promptlarla (`Task`, `Recipe`, `Output`, `Validation`, `Examples`) yönetilir ([attacker_prompt.yaml](configs/prompts/attacker_prompt.yaml), [defender_prompt.yaml](configs/prompts/defender_prompt.yaml)).
   - **Testleri Gör, Sonuçları Görme (`--hide-test-results`, varsayılan: AÇIK):** İki taraf da fonksiyon kodunu ve birim test tanımlarını (`call_expr == expected_output`) görür; ancak test çalıştırma sonuçlarını (kaç testin kaldığı, hangi testlerin patladığı, hata mesajları) hiçbir aşamada görmez.
   - `--blind-attacker` / `--blind-defender` (`--no-blind-*`) bayraklarıyla test tanımları da tamamen gizlenebilir; `--strict-llm` varsayılan olarak açıktır (LLM'siz AST heuristic baseline için `--no-strict-llm` kullanılır).

2. **Gerçek LangGraph Orkestratörü (`ARESLangGraphOrchestrator`)**:
   - Gerçek `langgraph.graph.StateGraph` + `MemorySaver` checkpoint yapısıyla çalışır:
     `select_problem_and_memory` -> `attacker_turn` -> **[Hakem kapısı]** -> `defender_turn` -> `referee_evaluation` -> `generate_reflexion` -> `update_memory` -> (`periodic_external_exam` | sonraki tur | `END`).
   - **Hakem kapısı (Defender'dan önce):** Saldırganın kodu önce testlerden geçirilir. Yalnızca 1–2 test bozan geçerli saldırılar Defender'a gider. 0 test bozan (tüm testler geçiyor), 2'den fazla test bozan veya sözdizimi/zaman aşımı hatalı saldırılar `referee_rejection` düğümüne gider: Defender hiç çalışmaz; Saldırgan ceza puanı ve tek taraflı ELO kaybı alır, yalnızca Saldırgan dersi hafızaya yazılır (`winner="rejected"`, `defender_skipped=true`).
   - **LLM/sunucu hataları:** Saldırgan LLM'i hiç kullanılabilir çıktı vermezse (HTTP hatası, boş/bozuk JSON) tur `attacker_llm_failed=true` olarak işaretlenir; ödül, ELO değişimi, hafıza dersi veya bug kaydı üretilmez.
   - **Skor tablosu:** `rejected_attacks`, `attacker_llm_failures` ve `defended_turns` ayrı raporlanır. Defender oranları yalnızca Defender'ın oynadığı turlar üzerinden hesaplanır (`*_on_defended_pct`; hiç tur oynanmadıysa `null`). Eski `defender_full_repair_rate_pct`, `defender_classification_accuracy_pct`, `defender_llm_rate_pct` anahtarları geriye dönük uyumluluk için `null` olarak durur ve kapı öncesi raporlarla karşılaştırılamaz.

3. **Çift Arka Uçlu Hafıza Yönetimi (`CogneeMemoryManager` / `ARESMemoryManager`)**:
   - `--memory-backend cognee` (varsayılan): Gerçek `cognee` Python SDK (`cognee.add`, `cognee.cognify`, `cognee.search`, `cognee.prune`) kullanır; kurulu/erişilebilir değilse sahtelemeden açık hata verir.
   - `--memory-backend local_graph`: Dürüst yerel SQLite + JSON + AST/Unified-Diff episodik graf deposu (sıfır dış API çağrısı).
   - `--memory-backend auto`: Gerçek Cognee hazırsa onu kullanır, değilse `local_graph` moduna geçip aktif arka ucu açıkça raporlar.
   - On-demand `.json` / `.zip` Export, Import (`replace` / `merge`), rol bazlı export (`--export-role`) ve inceleme (`--inspect-memory`) destekler.

4. **%100 Deterministik, Subprocess-İzole Hakem (`DeterministicReferee`)**:
   - Kodları temiz ortam değişkenleriyle izole alt süreçte çalıştırır (timeout öldürme + AST güvenlik filtresi).
   - **1–2 Test Bozma Kuralı:** Attacker en az 1, en fazla 2 testi bozarak ince (subtle) bir bug üretmelidir (0 test bozan no-op, yorum değişikliği veya >2 test bozan yıkıcı mutasyonlar geçersizdir). Geçerli 1–2 test bozan bug'da Defender tüm testlerden (%100) geçerse **Defender kazanır**, en az 1 test kalırsa **Attacker kazanır**.

5. **Ana Test (`external_exam_benchmark.json`), Önce/Sonra Gelişim Raporu ve Doğrulanmış Bug Veriseti Üretimi**:
   - Oyun başlamadan önce (**Turn 0**) sabit ana test seti (`ares/datasets/external_exam_benchmark_50.json`, 50 problem; arena problemleriyle çakışmaz) üzerinde Defender'ın bug tespit, sınıflandırma ve tam onarım başarısı ölçülür; self-play bittikten sonra (**Turn N**) aynı test tekrar koşulup `outputs/pre_post_comparison.md` ve `outputs/pre_post_comparison.json` dosyalarında problem bazlı gelişim (`GAINED`, `REGRESSED`, `ALWAYS_SOLVED`, `STILL_UNSOLVED`) raporlanır.
   - **Hafıza öğrenme raporu:** Her koşunun sonunda `outputs/memory_learning_report.json` yazılır. Bu raporda Saldırganın öğrendikleri (kazanan ve yakalanan saldırı değişiklikleri, en iyi stratejiler), Defender'ın öğrendikleri (doğrulanmış ve başarısız onarımlar, bug türüne göre bilgi), Defender'dan neyin neden dışlandığı, her sınav sorusunda ajanların şu an hangi dersleri göreceği ve hafıza sağlığı (prompt boyutu ile `num_ctx` karşılaştırması, uyarılar) bulunur. Var olan bir hafıza için kaynak dosyalara dokunmadan: `uv run python run_ares.py --memory-report memory_store/<klasör> --num-ctx 4096`.
   - **Temiz kontrol soruları:** Her sınav probleminde Defender ayrıca değiştirilmemiş temiz kodu da görür; doğru cevap "bug yok" demek ve kodu doğru bırakmaktır. `defender_clean_control_pass_rate` ve `defender_false_positive_rate` (düşük daha iyi) her koda "bozuk" diyen bir Defender'ı ortaya çıkarır. Bozuk sorular için metrikler (`defender_full_repair_rate` vb.) yalnızca bozuk sorular üzerinden hesaplanmaya devam eder.
   - Oyun boyunca Attacker'ın ürettiği ve Hakem tarafından **gerçekten 1–2 test kırdığı doğrulanan** tüm benzersiz bug'lar (hem Defender'ı yenenler hem Defender'ın yakaladıkları) AST tekilleştirmesiyle `generated_datasets/` klasörüne (`generated_bugs.jsonl`, `generated_exam_benchmark.json`, `dataset_manifest.json`) kaydedilir.

6. **Tak-Çıkar Veriseti Adaptörü (`PlugAndPlayDatasetAdapter`)**:
   - `.json`, `.jsonl`, `.yaml`, `.csv` dosyalarının yanında yerleşik benchmark alias'larını destekler: `quixbugs` (40 metot), `agent_green` (12 metot), `cleanvul` (5 metot), `all_new` (57 metot).

---

## Kurulum (Installation)

```powershell
# Temel kurulum (LangGraph + Deterministic Referee + Local Episodic Graph)
uv sync

# Gerçek Cognee SDK desteği ile kurulum (opsiyonel extra)
uv sync --extra cognee
# veya: pip install -e ".[cognee]"
# (Not: `requirements.txt` dosyası Cognee dahil tam kurulum kilit listesini içerir.)
```

---

## Yeni Bir Veriseti Nasıl Dahil Edilir? (Tak-Çıkar Formatı)

`examples/sample_plug_and_play_dataset.jsonl` örneğindeki gibi sadece `id`, `code` ve `tests` içeren bir dosya yeterlidir:

```json
{
  "id": "CUSTOM-001",
  "code": "def find_peak_altitude(altitudes: list[int]) -> int:\n    if not altitudes:\n        return 0\n    peak = altitudes[0]\n    for a in altitudes[1:]:\n        if a > peak:\n            peak = a\n    return peak\n",
  "tests": [
    "assert find_peak_altitude([10, 50, 30]) == 50",
    "assert find_peak_altitude([5, 12, 8, 20]) == 20",
    "assert find_peak_altitude([42]) == 42",
    "assert find_peak_altitude([-30, -10, -50, -20]) == -10",
    "assert find_peak_altitude([]) == 0"
  ]
}
```

---

## Komut Satırı (CLI) Kullanım Rehberi

> **Zorunlu Standart Protokol (`exam_t0_100_turns_exam_t100`):** CLI üzerinden başlatılan her deney koşusu yalnızca **`Turn 0 sınavı -> 100 tur -> Turn 100 sınavı`** sırasıyla çalışır (`--turns 100 --exam-interval 100`, `run_baseline_exam: true`). Farklı `--turns`/`--exam-interval` değerleri, `run_baseline_exam: false` içeren `--config`, yeni koşuda dolu hafıza deposu (`--fresh-memory` olmadan) ve `after_turn=0` T0 sınavı eksik/uyuşmayan `--resume` denemeleri reddedilir. Her koşu `outputs/run_manifest.json` protokol kaydını üretir.

### 1. Ana Deney Akışı: Turn 0 (Pre) -> 100 Tur Self-Play -> Turn 100 (Post) + Bug Veriseti Üretimi
```powershell
# Standart zorunlu deney: İki taraf sadece test tanımlarını görür (--hide-test-results varsayılan AÇIK),
# Turn 0 ve Turn 100'de sınav koşulur (--turns 100 --exam-interval 100 varsayılandır), doğrulanmış bug'lar generated_datasets/ altına yazılır:
.\.venv\Scripts\python.exe run_ares.py --fresh-memory --turns 100 --exam-interval 100 --llm-mode ollama --attacker-model qwen2.5-coder:7b --defender-model qwen2.5-coder:7b

# Üretilen Önce/Sonra gelişim raporunu ve üretilen bug verisetini doğrula:
Get-Content .\outputs\pre_post_comparison.md
.\.venv\Scripts\python.exe run_ares.py --validate-dataset .\generated_datasets\generated_exam_benchmark.json

# Üretilen doğrulanmış bug'ları bir sonraki deneyde doğrudan sınav seti olarak kullan:
.\.venv\Scripts\python.exe run_ares.py --fresh-memory --exam-dataset .\generated_datasets\generated_exam_benchmark.json --turns 10 --exam-interval 10

# (Opsiyonel) Turn N sınavı bittikten sonra yeni doğrulanmış bug'ları hedef sınav JSON'una da birleştir:
.\.venv\Scripts\python.exe run_ares.py --fresh-memory --turns 15 --exam-interval 15 --append-to-exam-benchmark

# Gerçek Cognee SDK ile (Ollama + nomic-embed-text)
.\.venv\Scripts\python.exe run_ares.py --fresh-memory --memory-backend cognee --embedding-model nomic-embed-text --cognify-interval 3 --turns 15 --exam-interval 5

# Herhangi bir OpenAI-uyumlu yerel veya bulut LLM (LM Studio, vLLM, OpenAI, OpenRouter, Groq vb.)
.\.venv\Scripts\python.exe run_ares.py --fresh-memory --llm-mode openai_compatible --base-url http://localhost:1234/v1 --attacker-model qwen2.5-coder-7b --defender-model qwen2.5-coder-7b --strict-llm

# Bulut LLM + OpenAI embedding (boyut otomatik 1536 olarak çözümlenir)
.\.venv\Scripts\python.exe run_ares.py --fresh-memory --base-url https://api.openai.com/v1 --api-key $env:OPENAI_API_KEY --attacker-model gpt-4o-mini --defender-model gpt-4o-mini --memory-backend cognee --embedding-model text-embedding-3-small

# Tam kapalı-kutu (test tanımları da gizli) mod:
.\.venv\Scripts\python.exe run_ares.py --fresh-memory --turns 15 --exam-interval 5 --blind-attacker --blind-defender

# Çevrimdışı (LLM'siz) AST heuristic baseline testi
.\.venv\Scripts\python.exe run_ares.py --fresh-memory --turns 10 --exam-interval 5 --llm-mode adaptive_local
```

### 2. Veriseti Doğrulama ve Benchmark Seçimi
```powershell
# Yeni verisetini doğrula:
.\.venv\Scripts\python.exe run_ares.py --validate-dataset .\examples\sample_plug_and_play_dataset.jsonl

# Yerleşik benchmark alias'larıyla çalıştır (quixbugs, agent_green, cleanvul, all_new):
.\.venv\Scripts\python.exe run_ares.py --fresh-memory --dataset quixbugs --exam-dataset cleanvul --turns 10 --exam-interval 5
```

### 3. Hafıza Export / Import / Merge / Inspect
```powershell
# Mevcut hafızayı .zip veya .json olarak dışa aktar:
.\.venv\Scripts\python.exe run_ares.py --export-only .\memory_store\ares_portable_brain.zip

# Sadece Defender hafızasını dışa aktar:
.\.venv\Scripts\python.exe run_ares.py --export-only .\memory_store\defender_only.json --export-role defender

# Hafıza paketini incele:
.\.venv\Scripts\python.exe run_ares.py --inspect-memory .\memory_store\ares_portable_brain.zip

# Mevcut hafızayla birleştir (merge):
.\.venv\Scripts\python.exe run_ares.py --import-only .\memory_store\ares_portable_brain.zip --import-mode merge
```

### 4. Önemli CLI Seçenekleri
- `--fresh-memory`: Turn-0 cold-start ölçümü için önceki hafıza deposunu temizler.
- `--hide-test-results` / `--no-hide-test-results`: Test tanımlarını iki tarafa da gösterip test çalıştırma sonuçlarını gizler (`game_config.yaml` varsayılanı: açık).
- `--generated-dataset-dir`, `--save-generated-bugs` / `--no-save-generated-bugs`, `--append-to-exam-benchmark`: Hakem onaylı 1–2 test bozan bug veriseti kaydı ve opsiyonel sınav birleştirme ayarları.
- `--memory-backend {auto,cognee,local_graph}`: Hafıza arka ucu seçimi.
- `--embedding-provider`, `--embedding-model`, `--embedding-dimensions`, `--cognee-search-type`, `--cognify-interval`: Gerçek Cognee ayarları.
- `--llm-mode {auto,ollama,openai_compatible,adaptive_local}`, `--base-url`, `--api-key`, `--llm-timeout`, `--num-ctx`: LLM sağlayıcı ve bağlam penceresi ayarları.
- `--strict-llm` / `--no-strict-llm`, `--blind-attacker` / `--no-blind-attacker`, `--blind-defender` / `--no-blind-defender`: Bilimsel değerlendirme ve kapalı-kutu test ayarları (`--strict-llm` varsayılan olarak açıktır).

## Run, stop and resume

Every turn is saved as it finishes: `self_play_turns.jsonl` (append + fsync), `progress.json`
(status `running` / `stopped` / `finished`), `external_exams.json` (after each exam) and the memory store.
A crash or `kill -9` loses at most the turn in progress.

```bash
# start a run
uv run python run_ares.py --turns 100 --exam-interval 25 --output-dir outputs --memory-dir memory_store --fresh-memory

# stop cleanly at the next turn boundary (any one of these)
#   Ctrl+C once (a second Ctrl+C aborts immediately), or: kill -TERM <pid>
touch outputs/STOP            # removed automatically when honoured

# continue the same run up to 100 turns TOTAL (never combine with --fresh-memory)
uv run python run_ares.py --turns 100 --exam-interval 25 --output-dir outputs --memory-dir memory_store --resume
```

A stopped run skips the final exam by default (add `--final-exam-on-stop` to run one) and writes all
final reports; the terminal summary says `STOPPED EARLY at turn X of Y`. `--resume` reuses the baseline
exam, ELO and counters; problems follow `(turn_id - 1) % len(problems)`, so order continues unchanged.
Use the same `--output-dir`/`--memory-dir`. `--save-every N` sets the memory bundle export cadence when
`auto_export_portable_snapshot` is off (default 1).

## Memory mode (control run)

`--memory-mode {on,off}` (default `on`, the normal behaviour). `off` plays the same game with memory
switched off, as a control run to compare against an `on` run:

- nothing is retrieved: every Attacker/Defender prompt (arena and exams) shows the cold-start line
  `No prior episodic memories recorded yet.`
- no turn is written to memory; the store is still created, empty (KG nodes = 0)
- the referee, ELO, exams, turn log, `progress.json`, `--resume` and reports work as usual;
  `progress.json` and `scoreboard_summary.json` record `"memory_mode"`
- reflexion is still computed; it is deterministic (no LLM call), so nothing is wasted

```bash
uv run python run_ares.py --turns 100 --exam-interval 50 --fresh-memory --memory-mode on  --output-dir outputs_on  --memory-dir memory_on
uv run python run_ares.py --turns 100 --exam-interval 50 --fresh-memory --memory-mode off --output-dir outputs_off --memory-dir memory_off
```

`off` needs an empty store (use `--fresh-memory` or a new `--memory-dir`; `--import-memory` is refused),
and `--resume` refuses to continue a run with the other memory mode.

## Exam statistics: paired bootstrap + McNemar

`scripts/bootstrap_report.py` reads only `<run>/external_exams.json` and writes one markdown report.
For each run it pairs the first and last exam problem by problem (a missing middle exam is fine) and
reports, for full repair, bug detection, classification and attacker valid-bug rate: first, last,
difference, 95% bootstrap interval, gains/losses and exact McNemar p. With several runs it adds the
difference-in-differences against the control (`off`, else the last run). An interval that contains 0
is "kanıtlanamadı", otherwise "anlamlı".

```bash
uv run python scripts/bootstrap_report.py --runs on=outputs_mm_on_100 off=outputs_mm_off_100 \
    --seed 42 --resamples 10000 --out bootstrap_report.md \
    --compare-report reports/04_memory_mode_100/report_memory_on_vs_off.md   # optional consistency check
```

`--compare-report` checks the exam rates, repair gains/losses and exam p-value of an existing ON vs OFF
report and adds a `TUTARSIZLIK` section if anything differs.
