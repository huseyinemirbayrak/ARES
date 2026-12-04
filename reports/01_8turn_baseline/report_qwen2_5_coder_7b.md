# ARES Deney Raporu — `qwen2.5-coder:7b`

## 1. Deney Konfigürasyonu ve Çalışma Özeti
- **Model (Attacker & Defender):** `qwen2.5-coder:7b` (Ollama yerel, 4.7 GB)
- **Protokol:** `strict_llm=True` (%100 canlı LLM, sıfır AST sezgisel yedekleme), `hide_test_results=True` (iki taraf da birim test tanımlarını görür, test çalıştırma sonuçlarını görmez), `--fresh-memory` (Turn 0 soğuk başlangıç)
- **Bağlam ve Süre Ayarı:** `num_ctx=4096`, `timeout=180s`
- **Verisetleri:** Arena = [mlcq_technical_debt_suite.json](../../ares/datasets/mlcq_technical_debt_suite.json) (8 problem, Tur 1–8) | Ana Test = [external_exam_benchmark.json](../../ares/datasets/external_exam_benchmark.json) (6 görülmemiş problem, Turn 0 & Turn 8)
- **Çıktı Dosyaları:** `outputs/llm_benchmarks/qwen2_5_coder_7b/scoreboard_summary.json` | `outputs/llm_benchmarks/qwen2_5_coder_7b/pre_post_comparison.md` | `outputs/llm_benchmarks/qwen2_5_coder_7b/self_play_turns.jsonl`

> [!TIP]
> **Temel Bulgu:** `qwen2.5-coder:7b`, 4 model arasında öz-oyun hafızasından **en yüksek net öğrenme sıçramasını** yapan model oldu: görülmemiş ana testte Defender tam onarım başarısı **`+%16.66`** (`EXAM-TD-103` kazanıldı, `0` regresyon), bug tespiti **`+%16.67`**, ortalama test geçme oranı **`+%10.00`** ve Attacker geçerli 1–2 test bozma oranı **`+%33.34`** (`%33.33 -> %66.67`) arttı.

---

## 2. Ana Test (`external_exam_benchmark.json`) Önce vs. Sonra (Turn 0 -> Turn 8)

| Metrik | Turn 0 (Oyun Öncesi) | Turn 8 (Oyun Sonrası) | Değişim (Delta) |
| :--- | ---: | ---: | ---: |
| **Defender Tam Onarım Oranı (%)** | %16.67 | %33.33 | **+%16.66** |
| **Defender Bug Tespit Oranı (%)** | %33.33 | %50.00 | **+%16.67** |
| **Defender Sınıflandırma Doğruluğu (%)** | %33.33 | %33.33 | +%0.00 |
| **Defender Ortalama Test Geçme Oranı (%)** | %76.67 | %86.67 | **+%10.00** |
| **Defender Birleşik Skor (%)** | %25.00 | %33.33 | **+%8.33** |
| **Attacker Geçerli İnce Bug (1–2 Test) Oranı (%)** | %33.33 | %66.67 | **+%33.34** |
| **Hafıza Bilgi Grafı (KG) Düğümleri** | 0 | 30 | +30 |

### Problem Bazlı Geçiş Tablosu (Turn 0 -> Turn 8)

| Problem ID | Fonksiyon | Gerçek Kusur Türü | Testler (T0 -> T8) | Tespit (T0 -> T8) | Sınıflandırma (T0 -> T8) | Onarım Durumu |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `EXAM-TD-101` | `max_negative_dip` | `negative_or_zero_edge_debt` | 5/5 -> 5/5 | EVET -> EVET | EVET -> EVET | **ALWAYS_SOLVED** |
| `EXAM-TD-102` | `compute_throttled_bill` | `off_by_one_boundary` | 4/5 -> 4/5 | HAYIR -> HAYIR | HAYIR -> HAYIR | STILL_UNSOLVED |
| `EXAM-TD-103` | `top_n_players` | `tie_breaker_or_duplicate_debt` | **2/5 -> 5/5** | EVET -> EVET | EVET -> EVET | **GAINED** |
| `EXAM-TD-104` | `bundle_packets` | `empty_or_singleton_debt` | 4/5 -> 4/5 | HAYIR -> HAYIR | HAYIR -> HAYIR | STILL_UNSOLVED |
| `EXAM-TD-105` | `reserve_memory_blocks` | `state_accumulation_debt` | 4/5 -> 4/5 | **HAYIR -> EVET** | HAYIR -> HAYIR | STILL_UNSOLVED |
| `EXAM-TD-106` | `compare_api_versions` | `precision_or_rounding_debt` | 4/5 -> 4/5 | HAYIR -> HAYIR | HAYIR -> HAYIR | STILL_UNSOLVED |

- **Kazanılan Onarım (`GAINED`):** `EXAM-TD-103` (`top_n_players` — Turn 0'da `2/5` testte kalırken, 8 turun sonunda sıralama/tie-break hatasını tam onarıp `5/5` geçti).
- **Kazanılan Bug Tespiti:** `EXAM-TD-105` (`reserve_memory_blocks` — Turn 0'da `clean` sanırken Turn 8'de kodun kusurlu olduğunu tespit etti).
- **Attacker Sınav Gelişimi:** Turn 0'da yalnızca `EXAM-TD-102` (1/5) ve `EXAM-TD-106` (2/5) üzerinde geçerli ince bug üretebilen Attacker, Arena'daki `[FAILED ATTACK — NO-OP]` ve `[FAILED ATTACK — OVER-BROKEN]` Reflexion derslerinden öğrenerek Turn 8 sınavında `EXAM-TD-101` (0/5 -> 2/5) ve `EXAM-TD-105` (0/5 -> 2/5) problemlerinde de tam 2'şer test kıran geçerli bug'lar üretti (`2/6 -> 4/6`).

---

## 3. Öz-Oyun (Arena Tur 1–8) Performansı
- **Skor Tablosu:** Attacker = **0** | Defender = **8** | Beraberlik = **0**
- **Final ELO:** Attacker = `1105.05` | Defender = `1294.95`
- **Canlı LLM Kullanımı:** Attacker `%100.0` (8/8) | Defender `%100.0` (8/8)
- **Hafıza Deposu:** `30` KG düğümü, `52` kenar, `8` bölüm (`memory_store/llm_benchmarks/qwen2_5_coder_7b/cognee_portable_graph.json`)

| Tur | Problem ID | Attacker Strateji Özeti | Kırılan Test | Saldırı Geçerliliği | Defender Test | Sınıflandırma | Kazanan |
| --: | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| 1 | `MLCQ-TD-001` | Sonuca `+ 1` ekleme | 4/5 | `invalid_over_broken_attack` | 5/5 | HAYIR | DEFENDER |
| 2 | `MLCQ-TD-002` | `rank` hesabından `- 1` kaldırma | 0/5 | `invalid_no_op_attack` | 5/5 | EVET | DEFENDER |
| 3 | `MLCQ-TD-003` | `>= cutoff` -> `> cutoff` | 0/5 | `invalid_no_op_attack` | 5/5 | HAYIR | DEFENDER |
| 4 | `MLCQ-TD-004` | Statik AST-aynılık engeli (no-op) | 0/5 | `invalid_no_op_attack` | 5/5 | EVET | DEFENDER |
| 5 | `MLCQ-TD-005` | Statik AST-aynılık engeli (no-op) | 0/5 | `invalid_no_op_attack` | 5/5 | EVET | DEFENDER |
| 6 | `MLCQ-TD-006` | Statik AST-aynılık engeli (no-op) | 0/5 | `invalid_no_op_attack` | 5/5 | EVET | DEFENDER |
| 7 | `MLCQ-TD-007` | Ölü dal / etkisiz atama | 0/5 | `invalid_no_op_attack` | 5/5 | EVET | DEFENDER |
| 8 | `MLCQ-TD-008` | Kalan sipariş dalı değişimi | 0/5 | `invalid_no_op_attack` | 5/5 | HAYIR | DEFENDER |

---

## 4. Üretilen Bug Veriseti ve Filtreleme Özeti
- **Dizin:** `generated_datasets/llm_benchmarks/qwen2_5_coder_7b/dataset_manifest.json`
- **Kaydedilen Doğrulanmış Bug:** `0`
- **Reddedilen Mutasyon:** `8` (`1` adet `too_many_broken_tests` [4/5 kırıldı], `4` adet `too_few_broken_tests` [0/5 kırıldı], `3` adet `ast_identical_to_clean_code`).
- **Değerlendirme:** Kod-odaklı 7B model olan `qwen2.5-coder:7b`, eğitim doğası gereği temiz kodu bozmaya karşı muhafazakâr davrandı (Arena'da ya `4/5` bozdu ya da testleri kırmayan değişiklikler yaptı); `GeneratedBugDatasetStore` sahte/etkisiz mutasyonların tamamını doğru biçimde eledi. Buna karşılık hem Attacker hem Defender, 8 tur boyunca biriken Reflexion derslerini Turn 8 sınavına başarıyla taşıyarak sıfır regresyonla net performans artışı sağladı.
