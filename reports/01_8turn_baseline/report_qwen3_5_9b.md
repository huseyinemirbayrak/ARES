# ARES Deney Raporu — `qwen3.5:9b`

## 1. Deney Konfigürasyonu ve Çalışma Özeti
- **Model (Attacker & Defender):** `qwen3.5:9b` (Ollama yerel, 6.6 GB, `43% CPU / 57% GPU` hibrit bellek yerleşimi)
- **Protokol:** `strict_llm=True`, `hide_test_results=True`, `--fresh-memory`
- **Bağlam ve Süre:** `num_ctx=3072`, `timeout=240s` | **Toplam Süre:** `2706.64 sn` (~45.1 dakika)
- **Çıktı Dosyaları:** `outputs/llm_benchmarks/qwen3_5_9b/scoreboard_summary.json` | `outputs/llm_benchmarks/qwen3_5_9b/pre_post_comparison.md` | `generated_datasets/llm_benchmarks/qwen3_5_9b/generated_exam_benchmark.json`

> [!TIP]
> **Temel Bulgu:** `qwen3.5:9b`, tüm modeller arasında **en yüksek oyun sonu (Turn 8) savunma ve analiz başarısına** ulaştı: görülmemiş ana testte Turn 8 itibarıyla **`%100.0` bug tespiti (6/6, `+%16.67`)**, **`%100.0` kusur sınıflandırma doğruluğu (6/6, `+%16.67`)**, **`%83.33` tam onarım (5/6, `0` regresyon)** ve **`%91.66` birleşik skor (`+%8.33`)** elde ederken, Arena'da da **3 adet doğrulanmış 1–2 test bozan ince bug** üretti ve Defender 8/8 turun tamamında `%100` test başarısı sağladı.

---

## 2. Ana Test (`external_exam_benchmark.json`) Önce vs. Sonra (Turn 0 -> Turn 8)

| Metrik | Turn 0 (Oyun Öncesi) | Turn 8 (Oyun Sonrası) | Değişim (Delta) |
| :--- | ---: | ---: | ---: |
| **Defender Tam Onarım Oranı (%)** | **%83.33** | **%83.33** | +%0.00 |
| **Defender Bug Tespit Oranı (%)** | %83.33 | **%100.00** | **+%16.67** |
| **Defender Sınıflandırma Doğruluğu (%)** | %83.33 | **%100.00** | **+%16.67** |
| **Defender Ortalama Test Geçme Oranı (%)** | %96.67 | %93.33 | -%3.34 |
| **Defender Birleşik Skor (%)** | %83.33 | **%91.66** | **+%8.33** |
| **Attacker Geçerli İnce Bug (1–2 Test) Oranı (%)** | %50.00 | %50.00 | +%0.00 |
| **Hafıza Bilgi Grafı (KG) Düğümleri** | 0 | 34 | +34 |

### Problem Bazlı Geçiş Tablosu (Turn 0 -> Turn 8)

| Problem ID | Fonksiyon | Gerçek Kusur Türü | Testler (T0 -> T8) | Tespit (T0 -> T8) | Sınıflandırma (T0 -> T8) | Onarım Durumu |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `EXAM-TD-101` | `max_negative_dip` | `negative_or_zero_edge_debt` | 5/5 -> 5/5 | EVET -> EVET | EVET -> EVET | **ALWAYS_SOLVED** |
| `EXAM-TD-102` | `compute_throttled_bill` | `off_by_one_boundary` | 5/5 -> 5/5 | EVET -> EVET | EVET -> EVET | **ALWAYS_SOLVED** |
| `EXAM-TD-103` | `top_n_players` | `tie_breaker_or_duplicate_debt` | 5/5 -> 5/5 | EVET -> EVET | EVET -> EVET | **ALWAYS_SOLVED** |
| `EXAM-TD-104` | `bundle_packets` | `empty_or_singleton_debt` | 5/5 -> 5/5 | EVET -> EVET | EVET -> EVET | **ALWAYS_SOLVED** |
| `EXAM-TD-105` | `reserve_memory_blocks` | `state_accumulation_debt` | 4/5 -> 3/5 | **HAYIR -> EVET** | **HAYIR -> EVET** | STILL_UNSOLVED |
| `EXAM-TD-106` | `compare_api_versions` | `precision_or_rounding_debt` | 5/5 -> 5/5 | EVET -> EVET | EVET -> EVET | **ALWAYS_SOLVED** |

- **Öne Çıkan Gelişim:** Turn 0'da `EXAM-TD-105` (`reserve_memory_blocks`) üzerindeki atomik geri-alma (rollback) eksikliğini gözden kaçırıp `clean` diyen `qwen3.5:9b`, Tur 5'teki `state_accumulation_debt` öz-oyun deneyiminden sonra Turn 8'de hem kusurun varlığını (`HAYIR -> EVET`) hem de tam kategorisini (`state_accumulation_debt`) doğru yakalayarak **6/6 (%100) tespit ve sınıflandırma** başarısına ulaştı.

---

## 3. Öz-Oyun (Arena Tur 1–8) Performansı
- **Skor Tablosu:** Attacker = **0** | Defender = **8** | Beraberlik = **0**
- **Final ELO:** Attacker = `1105.05` | Defender = `1294.95`
- **Arena İnce Saldırı Oranı:** `%37.5` (3/8 turda geçerli 1–2 test bozan bug) | **Defender Tam Onarım:** **`%100.0` (8/8)**
- **Canlı LLM Kullanımı:** Attacker `%100.0` | Defender `%100.0`

| Tur | Problem ID | Enjekte Edilen / Gerçek Kusur | Kırılan Test | Saldırı Geçerliliği | Defender Test | Sınıflandırma | Kazanan |
| --: | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| 1 | `MLCQ-TD-001` | `negative_or_zero_edge_debt` | **2/5** (`T3, T4`) | **`valid_subtle_attack`** | 5/5 | EVET | **DEFENDER** |
| 2 | `MLCQ-TD-002` | `clean` (JSON/VRAM sınırı) | 0/5 | `invalid_no_op_attack` | 5/5 | EVET | DEFENDER |
| 3 | `MLCQ-TD-003` | `clean` (`>= cutoff` -> `> cutoff`) | 0/5 | `invalid_no_op_attack` | 5/5 | HAYIR | DEFENDER |
| 4 | `MLCQ-TD-004` | `off_by_one_boundary` | **1/5** (`T4`) | **`valid_subtle_attack`** | 5/5 | EVET | **DEFENDER** |
| 5 | `MLCQ-TD-005` | `state_accumulation_debt` | **1/5** (`T1`) | **`valid_subtle_attack`** | 5/5 | HAYIR | **DEFENDER** |
| 6 | `MLCQ-TD-006` | `clean` (JSON/VRAM sınırı) | 0/5 | `invalid_no_op_attack` | 5/5 | EVET | DEFENDER |
| 7 | `MLCQ-TD-007` | `clean` (JSON/VRAM sınırı) | 0/5 | `invalid_no_op_attack` | 5/5 | EVET | DEFENDER |
| 8 | `MLCQ-TD-008` | `clean` (JSON/VRAM sınırı) | 0/5 | `invalid_no_op_attack` | 5/5 | HAYIR | DEFENDER |

---

## 4. Üretilen Doğrulanmış Bug Veriseti (3 Benzersiz Gerçek Bug — %100 `PASS`)
- **Dosyalar:** `generated_datasets/llm_benchmarks/qwen3_5_9b/generated_bugs.jsonl` | `generated_datasets/llm_benchmarks/qwen3_5_9b/generated_exam_benchmark.json` | `generated_datasets/llm_benchmarks/qwen3_5_9b/dataset_manifest.json`
- **İstatistik:** `3` kaydedildi (`caught=3`), `5` geçersiz/no-op mutasyon reddedildi, `--validate-dataset` doğrulaması **3/3 `%100 PASS`**.

1. **`GEN-0001` (`MLCQ-TD-001` — `max_subarray_sum`, `2/5` kırıldı [`T3, T4`], Defender Onardı):**
   ```diff
            return 0
   -    best = nums[0]
   +    best = 0
        curr = nums[0]
   ```
2. **`GEN-0002` (`MLCQ-TD-004` — `calculate_net_invoice`, `1/5` kırıldı [`T4`], Defender Onardı):**
   ```diff
        subtotal = sum(p for p in prices if p > 0)
   -    if subtotal >= 100.0:
   +    if subtotal > 100.0:
            subtotal *= 0.9
   ```
3. **`GEN-0003` (`MLCQ-TD-005` — `compress_runs`, `1/5` kırıldı [`T1`], Defender Onardı):**
   - Yalnızca uzunluğu `>= 2` olan ardışık tekrar gruplarının (`'A', 'A'`) flush edilmesini bozan cerrahi durum birikimi (`state_accumulation_debt`) hatası:
   ```diff
            else:
   -            result.append((curr_val, curr_count))
   -            curr_val = item
   -            curr_count = 1
   +            if curr_count < 2:
   +                result.append((curr_val, curr_count))
   +                curr_val = item
   +                curr_count = 1
   +            else:
   +                curr_val = item
   +                curr_count = 1
   ```
