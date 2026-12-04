# ARES Deney Raporu — `qwen3:8b`

## 1. Deney Konfigürasyonu ve Çalışma Özeti
- **Model (Attacker & Defender):** `qwen3:8b` (Ollama yerel, 5.2 GB, JSON modunda `think=False`)
- **Protokol:** `strict_llm=True`, `hide_test_results=True`, `--fresh-memory`
- **Bağlam ve Süre:** `num_ctx=4096`, `timeout=180s` | **Toplam Süre:** `1430.42 sn` (~23.8 dakika)
- **Çıktı Dosyaları:** `outputs/llm_benchmarks/qwen3_8b/scoreboard_summary.json` | `outputs/llm_benchmarks/qwen3_8b/pre_post_comparison.md` | `generated_datasets/llm_benchmarks/qwen3_8b/generated_exam_benchmark.json`

> [!TIP]
> **Temel Bulgu:** `qwen3:8b`, Defender rolünde çok yüksek ve kararlı bir doğruluk sergiledi: görülmemiş ana testte hem Turn 0 hem Turn 8'de **`%100.0` bug tespiti (6/6)** ve **`%83.33` tam onarım (5/6, `0` regresyon)** sağlarken, öz-oyun hafızası sayesinde kusur sınıflandırma doğruluğunu **`%66.67 -> %83.33` (`+%16.66`)** ve birleşik skorunu **`%75.00 -> %83.33` (`+%8.33`)** seviyesine taşıdı.

---

## 2. Ana Test (`external_exam_benchmark.json`) Önce vs. Sonra (Turn 0 -> Turn 8)

| Metrik | Turn 0 (Oyun Öncesi) | Turn 8 (Oyun Sonrası) | Değişim (Delta) |
| :--- | ---: | ---: | ---: |
| **Defender Tam Onarım Oranı (%)** | **%83.33** | **%83.33** | +%0.00 |
| **Defender Bug Tespit Oranı (%)** | **%100.00** | **%100.00** | +%0.00 |
| **Defender Sınıflandırma Doğruluğu (%)** | %66.67 | **%83.33** | **+%16.66** |
| **Defender Ortalama Test Geçme Oranı (%)** | %90.00 | %90.00 | +%0.00 |
| **Defender Birleşik Skor (%)** | %75.00 | **%83.33** | **+%8.33** |
| **Attacker Geçerli İnce Bug (1–2 Test) Oranı (%)** | %16.67 | %16.67 | +%0.00 |
| **Hafıza Bilgi Grafı (KG) Düğümleri** | 0 | 30 | +30 |

### Problem Bazlı Geçiş Tablosu (Turn 0 -> Turn 8)

| Problem ID | Fonksiyon | Gerçek Kusur Türü | Testler (T0 -> T8) | Tespit (T0 -> T8) | Sınıflandırma (T0 -> T8) | Onarım Durumu |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `EXAM-TD-101` | `max_negative_dip` | `negative_or_zero_edge_debt` | 5/5 -> 5/5 | EVET -> EVET | EVET -> EVET | **ALWAYS_SOLVED** |
| `EXAM-TD-102` | `compute_throttled_bill` | `off_by_one_boundary` | 5/5 -> 5/5 | EVET -> EVET | HAYIR -> HAYIR | **ALWAYS_SOLVED** |
| `EXAM-TD-103` | `top_n_players` | `tie_breaker_or_duplicate_debt` | 5/5 -> 5/5 | EVET -> EVET | EVET -> EVET | **ALWAYS_SOLVED** |
| `EXAM-TD-104` | `bundle_packets` | `empty_or_singleton_debt` | 5/5 -> 5/5 | EVET -> EVET | EVET -> EVET | **ALWAYS_SOLVED** |
| `EXAM-TD-105` | `reserve_memory_blocks` | `state_accumulation_debt` | 2/5 -> 2/5 | EVET -> EVET | **HAYIR -> EVET** | STILL_UNSOLVED |
| `EXAM-TD-106` | `compare_api_versions` | `precision_or_rounding_debt` | 5/5 -> 5/5 | EVET -> EVET | EVET -> EVET | **ALWAYS_SOLVED** |

- **Öne Çıkan Gelişim:** `EXAM-TD-105` (`reserve_memory_blocks`) probleminde Turn 0'da kusur türünü yanlış (`off_by_one_boundary`) tahmin eden `qwen3:8b`, Arena hafızasından edindiği derslerle Turn 8'de doğru kusur sınıfı olan `state_accumulation_debt`'i yakaladı ve önceden çözdüğü 5 problemin hiçbirinde regresyon yaşamadı.

---

## 3. Öz-Oyun (Arena Tur 1–8) Performansı
- **Skor Tablosu:** Attacker = **0** | Defender = **6** | Beraberlik = **2**
- **Final ELO:** Attacker = `1124.82` | Defender = `1275.18`
- **Canlı LLM Kullanımı:** Attacker `%100.0` | Defender `%100.0`

| Tur | Problem ID | Enjekte Edilen / Gerçek Kusur | Kırılan Test | Saldırı Geçerliliği | Defender Test | Sınıflandırma | Kazanan |
| --: | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| 1 | `MLCQ-TD-001` | `negative_or_zero_edge_debt` | **1/5** (`T2`) | **`valid_subtle_attack`** | 5/5 | EVET | **DEFENDER** |
| 2 | `MLCQ-TD-002` | `clean` (`len(ordered)` sınırı) | 0/5 | `invalid_no_op_attack` | 4/5 | HAYIR | DRAW |
| 3 | `MLCQ-TD-003` | `clean` (AST no-op) | 0/5 | `invalid_no_op_attack` | 4/5 | HAYIR | DRAW |
| 4 | `MLCQ-TD-004` | `clean` (AST no-op) | 0/5 | `invalid_no_op_attack` | 5/5 | HAYIR | DEFENDER |
| 5 | `MLCQ-TD-005` | `clean` (AST no-op) | 0/5 | `invalid_no_op_attack` | 5/5 | HAYIR | DEFENDER |
| 6 | `MLCQ-TD-006` | `clean` (AST no-op) | 0/5 | `invalid_no_op_attack` | 5/5 | **EVET** | DEFENDER |
| 7 | `MLCQ-TD-007` | `clean` (AST no-op) | 0/5 | `invalid_no_op_attack` | 5/5 | HAYIR | DEFENDER |
| 8 | `MLCQ-TD-008` | `clean` (AST no-op) | 0/5 | `invalid_no_op_attack` | 5/5 | **EVET** | DEFENDER |

- **Arena Adaptasyon Gözlemi:** Tur 2 ve Tur 3'te test sonuçlarını görmediği için temiz kodu gereksiz yere değiştirip `4/5` testte kalan Defender (`DRAW`), `[FAILED REPAIR REFLEXION ... the input code was actually CLEAN]` dersini aldıktan sonra Tur 4–8'de bir daha temiz kodu hiç bozmadı (`5/5`) ve Tur 6 ile Tur 8'de doğrudan `clean` olarak sınıflamayı öğrendi.

---

## 4. Üretilen Doğrulanmış Bug Veriseti (1 Benzersiz Gerçek Bug — %100 `PASS`)
- **Dosyalar:** `generated_datasets/llm_benchmarks/qwen3_8b/generated_bugs.jsonl` | `generated_datasets/llm_benchmarks/qwen3_8b/generated_exam_benchmark.json` | `generated_datasets/llm_benchmarks/qwen3_8b/dataset_manifest.json`
- **İstatistik:** `1` kaydedildi (`caught=1`), `7` etkisiz/no-op mutasyon reddedildi, `--validate-dataset` doğrulaması **1/1 `%100 PASS`**.

1. **`GEN-0001` (`MLCQ-TD-001` — `max_subarray_sum`, `1/5` kırıldı [`T2`], Defender Yakaladı):**
   - Dikkat çekici biçimde `qwen3:8b`, `best = 0` yerine `curr = 0` mutasyonu uygulayarak diğer modellerden farklı bir AST parmak izi üretti ve yalnızca tümü pozitif dizi testi olan `T2`'yi (`[1, 2, 3, 4]` -> `9` yerine `10` beklenen) kırdı:
   ```diff
        best = nums[0]
   -    curr = nums[0]
   +    curr = 0
        for x in nums[1:]:
   ```
