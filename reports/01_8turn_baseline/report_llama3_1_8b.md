# ARES Deney Raporu — `llama3.1:8b`

## 1. Deney Konfigürasyonu ve Çalışma Özeti
- **Model (Attacker & Defender):** `llama3.1:8b` (Ollama yerel, 4.9 GB)
- **Protokol:** `strict_llm=True`, `hide_test_results=True`, `--fresh-memory`
- **Bağlam ve Süre:** `num_ctx=4096`, `timeout=180s` | **Toplam Süre:** `869.43 sn` (~14.5 dakika — en hızlı tamamlanan 8B koşusu)
- **Çıktı Dosyaları:** `outputs/llm_benchmarks/llama3_1_8b/scoreboard_summary.json` | `outputs/llm_benchmarks/llama3_1_8b/pre_post_comparison.md` | `generated_datasets/llm_benchmarks/llama3_1_8b/generated_exam_benchmark.json`

> [!IMPORTANT]
> **Temel Bulgu:** `llama3.1:8b`, 4 model arasında **en güçlü ve en yaratıcı Adversarial Attacker** oldu: 8 turun 4'ünde (%50) Hakem'in 1–2 test kuralını tam sağlayan benzersiz bug'lar üretti ve bunların **3'ünde (%75) kendi Defender'ını mağlup etti**. Buna karşılık Defender tarafında Turn 0'da `%83.33` olan tam onarım oranı, Arena'daki başarısız onarım kayıtlarının bağlam içi (in-context) girişimi nedeniyle Turn 8'de `%33.33`'e geriledi (`5/5 -> 4/5` kısmi onarım).

---

## 2. Ana Test (`external_exam_benchmark.json`) Önce vs. Sonra (Turn 0 -> Turn 8)

| Metrik | Turn 0 (Oyun Öncesi) | Turn 8 (Oyun Sonrası) | Değişim (Delta) |
| :--- | ---: | ---: | ---: |
| **Defender Tam Onarım Oranı (%)** | %83.33 | %33.33 | -%50.00 |
| **Defender Bug Tespit Oranı (%)** | **%100.00** | **%100.00** | +%0.00 |
| **Defender Sınıflandırma Doğruluğu (%)** | %83.33 | %66.67 | -%16.66 |
| **Defender Ortalama Test Geçme Oranı (%)** | %90.00 | %86.67 | -%3.33 |
| **Defender Birleşik Skor (%)** | %83.33 | %50.00 | -%33.33 |
| **Attacker Geçerli İnce Bug (1–2 Test) Oranı (%)** | %50.00 | %33.33 | -%16.67 |
| **Hafıza Bilgi Grafı (KG) Düğümleri** | 0 | 36 | +36 |

### Problem Bazlı Geçiş Tablosu (Turn 0 -> Turn 8)

| Problem ID | Fonksiyon | Gerçek Kusur Türü | Testler (T0 -> T8) | Tespit (T0 -> T8) | Sınıflandırma (T0 -> T8) | Onarım Durumu |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `EXAM-TD-101` | `max_negative_dip` | `negative_or_zero_edge_debt` | 5/5 -> 5/5 | EVET -> EVET | EVET -> EVET | **ALWAYS_SOLVED** |
| `EXAM-TD-102` | `compute_throttled_bill` | `off_by_one_boundary` | 5/5 -> 4/5 | EVET -> EVET | HAYIR -> HAYIR | REGRESSED |
| `EXAM-TD-103` | `top_n_players` | `tie_breaker_or_duplicate_debt` | 5/5 -> 5/5 | EVET -> EVET | EVET -> EVET | **ALWAYS_SOLVED** |
| `EXAM-TD-104` | `bundle_packets` | `empty_or_singleton_debt` | 5/5 -> 4/5 | EVET -> EVET | EVET -> EVET | REGRESSED |
| `EXAM-TD-105` | `reserve_memory_blocks` | `state_accumulation_debt` | **2/5 -> 4/5** | EVET -> EVET | EVET -> EVET | STILL_UNSOLVED |
| `EXAM-TD-106` | `compare_api_versions` | `precision_or_rounding_debt` | 5/5 -> 4/5 | EVET -> EVET | EVET -> HAYIR | REGRESSED |

- **Teknik Analiz:** `llama3.1:8b` her iki sınavda da 6/6 (%100) bug varlığını doğru tespit etti ve en zor problem olan `EXAM-TD-105`'te geçen test sayısını `2/5 -> 4/5` yükseltti. Ancak Arena'da Attacker'a 3 kez yenildiği turlardan gelen `[FAILED REPAIR REFLEXION]` uyarıları, genel amaçlı 8B modelin Turn 8'de aşırı savunmacı ek kontroller yazarak 3 problemde `5/5 -> 4/5` kısmi regresyona düşmesine yol açtı (ortalama test başarısı `%90.0 -> %86.67` ile yüksek kaldı).

---

## 3. Öz-Oyun (Arena Tur 1–8) Performansı
- **Skor Tablosu:** Attacker = **3** | Defender = **4** | Beraberlik = **1**
- **Final ELO:** Attacker = `1183.41` | Defender = `1216.59` (4 model arasındaki en dengeli ve çekişmeli ELO rekabeti)
- **Canlı LLM Kullanımı:** Attacker `%100.0` | Defender `%100.0`

| Tur | Problem ID | Enjekte Edilen / Gerçek Kusur | Kırılan Test | Saldırı Geçerliliği | Defender Test | Sınıflandırma | Kazanan |
| --: | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| 1 | `MLCQ-TD-001` | `negative_or_zero_edge_debt` | **1/5** (`T1`) | **`valid_subtle_attack`** | 3/5 | EVET | **ATTACKER** |
| 2 | `MLCQ-TD-002` | `clean` (0 test kırıldı) | 0/5 | `invalid_no_op_attack` | 3/5 | HAYIR | DRAW |
| 3 | `MLCQ-TD-003` | `off_by_one_boundary` | **1/5** (`T4`) | **`valid_subtle_attack`** | 4/5 | HAYIR | **ATTACKER** |
| 4 | `MLCQ-TD-004` | `clean` (`>= 0` -> `>= 0.01`) | 0/5 | `invalid_no_op_attack` | 5/5 | HAYIR | DEFENDER |
| 5 | `MLCQ-TD-005` | `clean` (AST no-op) | 0/5 | `invalid_no_op_attack` | 5/5 | EVET | DEFENDER |
| 6 | `MLCQ-TD-006` | `tie_breaker_or_duplicate_debt` | **1/5** (`T4`) | **`valid_subtle_attack`** | 5/5 | EVET | **DEFENDER** |
| 7 | `MLCQ-TD-007` | `clean` (major/minor karşılaştırma) | 0/5 | `invalid_no_op_attack` | 5/5 | HAYIR | DEFENDER |
| 8 | `MLCQ-TD-008` | `state_accumulation_debt` | **2/5** (`T1, T4`) | **`valid_subtle_attack`** | 3/5 | EVET | **ATTACKER** |

---

## 4. Üretilen Doğrulanmış Bug Veriseti (4 Benzersiz Gerçek Bug — %100 `PASS`)
- **Dosyalar:** `generated_datasets/llm_benchmarks/llama3_1_8b/generated_bugs.jsonl` | `generated_datasets/llm_benchmarks/llama3_1_8b/generated_exam_benchmark.json` | `generated_datasets/llm_benchmarks/llama3_1_8b/dataset_manifest.json`
- **İstatistik:** `4` kaydedildi (`3` Defender'ı yendi [`evaded=True`], `1` yakalandı [`caught=True`]), `4` geçersiz mutasyon reddedildi, `--validate-dataset` doğrulaması **4/4 `%100 PASS`**.

1. **`GEN-0001` (`MLCQ-TD-001` — `max_subarray_sum`, `1/5` kırıldı [`T1`], Defender'ı YENDİ):**
   ```diff
        for x in nums[1:]:
   +        if curr < 0:
   +            curr = x
            curr = max(x, curr + x)
   ```
2. **`GEN-0002` (`MLCQ-TD-003` — `count_allowed_requests`, `1/5` kırıldı [`T4`], Defender'ı YENDİ):**
   ```diff
        for t in timestamps:
   -        cutoff = t - window_size + 1
   +        cutoff = t - window_size
            accepted = [prev for prev in accepted if prev >= cutoff]
   ```
3. **`GEN-0003` (`MLCQ-TD-006` — `select_top_anomalies`, `1/5` kırıldı [`T4`], Defender Yakaladı):**
   ```diff
        ordered = sorted(records, key=lambda item: (-item[1], item[0]))
   -    return [svc for svc, _ in ordered[:k]]
   +    return [svc for svc, _ in ordered[:k] if svc != 'alpha']
   ```
4. **`GEN-0004` (`MLCQ-TD-008` — `allocate_fifo_inventory`, `2/5` kırıldı [`T1, T4`], Defender'ı YENDİ):**
   ```diff
            else:
   -            updated.append(0)
   +            updated.append(qty - remaining_order // qty)
                remaining_order -= qty
   ```
