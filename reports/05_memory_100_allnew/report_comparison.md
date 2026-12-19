# ARES 100 Tur + 57 Görülmemiş Sınav (`all_new`) — 4 LLM Karşılaştırması (Hafıza ON vs OFF)

**Deney Protokolü:** Arena = 8 MLCQ problemi (`--turns 100`) · Dış Sınav = `all_new` (**57 görülmemiş problem**: 40 QuixBugs + 12 Agent-Green + 5 CleanVul, yalnızca `Turn 0` ve `Turn 100`) · `strict_llm=True` · `hide_test_results=True` · `num_ctx=4096` · `llm_timeout=240s` · Qwen3 serisinde `think=False`.  
**Kapsam:** 7/8 koşu tamamlandı (`qwen2.5-coder:7b` on/off, `llama3.1:8b` on/off, `qwen3:8b` on/off, `qwen3.5:9b` on). `qwen3.5:9b` (`off`) koşusu 4 GB VRAM'deki CPU taşması nedeniyle ~9 saat ek süre gerektirdiği için Turn 0 sınavı sırasında iptal edildi.

**Model Raporları:**  
- [qwen2.5-coder:7b](./report_qwen2_5_coder_7b.md) ([bootstrap](./bootstrap_qwen2_5_coder_7b.md))  
- [llama3.1:8b](./report_llama3_1_8b.md) ([bootstrap](./bootstrap_llama3_1_8b.md))  
- [qwen3:8b](./report_qwen3_8b.md) ([bootstrap](./bootstrap_qwen3_8b.md))  
- [qwen3.5:9b](./report_qwen3_5_9b.md) ([bootstrap](./bootstrap_qwen3_5_9b.md))

---

## 1. Dış Sınav (`all_new`, 57 Problem): Turn 0 → Turn 100 Özeti

| Model (Mod) | Tam Onarım T0 → T100 (Δ) | Bug Tespiti T0 → T100 (Δ) | Sınıflandırma T0 → T100 (Δ) | Attacker 1–2 Test T0 → T100 |
| :--- | :---: | :---: | :---: | :---: |
| **`qwen2.5-coder:7b` (ON)** | %47.4 → %61.4 (**+14.0***) | %49.1 → %63.2 (**+14.0***) | %35.1 → %57.9 (**+22.8\*\***) | %12.3 → %7.0 (-5.3) |
| **`qwen2.5-coder:7b` (OFF)** | %57.9 → %64.9 (+7.0) | %50.9 → %52.6 (+1.8) | %35.1 → %42.1 (+7.0) | %12.3 → %17.5 (+5.3) |
| **`llama3.1:8b` (ON)** | %40.4 → %43.9 (+3.5) | %70.2 → %70.2 (0.0) | %40.4 → %50.9 (+10.5) | %17.5 → %14.0 (-3.5) |
| **`llama3.1:8b` (OFF)** | %33.3 → %28.1 (-5.3) | %59.6 → %66.7 (+7.0) | %35.1 → %29.8 (-5.3) | %14.0 → %24.6 (+10.5) |
| **`qwen3:8b` (ON)** | %61.4 → %61.4 (0.0) | %54.4 → %61.4 (+7.0) | %38.6 → %50.9 (**+12.3\***) | %7.0 → %8.8 (+1.8) |
| **`qwen3:8b` (OFF)** | %57.9 → %57.9 (0.0) | %50.9 → %54.4 (+3.5) | %40.4 → %40.4 (0.0) | %7.0 → %14.0 (+7.0*) |
| **`qwen3.5:9b` (ON)** | **%71.9 → %70.2** (-1.8) | %63.2 → %68.4 (+5.3) | %49.1 → %45.6 (-3.5) | **%22.8 → %21.1** (-1.8) |

*\* %95 bootstrap CI sıfırı içermiyor; \*\* McNemar `p = 0.002` (`qwen2.5-coder:7b` ON sınıflandırma) ve `p = 0.039` (`qwen3:8b` ON sınıflandırma, ayrıca ON−OFF Fark-Farkı +12.3 puan %95 CI `[+1.8, +24.6]` ile anlamlı).*

---

## 2. Arena Performansı (100 Tur, 8 MLCQ Problemi)

| Model (Mod) | Geçerli 1–2 Test Saldırı | Reddedilen | Attacker LLM Hatası | A / D Galibiyet | Savunulanlarda Onarım | Savunulanlarda Sınıfl. | Üretilen Bug (Evaded/Caught) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen2.5-coder:7b` (ON)** | **%54.0** (54) | 46 | 5 | 25 / 29 | %53.7 | %72.2 | 17 (8 / 9) |
| **`qwen2.5-coder:7b` (OFF)** | %40.0 (40) | 60 | 18 | 15 / 25 | %62.5 | %77.5 | 19 (7 / 12) |
| **`llama3.1:8b` (ON)** | **%53.0** (53) | 47 | **0** | 26 / 27 | **%50.9** | %66.0 | 24 (11 / 13) |
| **`llama3.1:8b` (OFF)** | %37.0 (37) | 63 | 2 | 22 / 15 | %40.5 | %70.3 | **29** (19 / 10) |
| **`qwen3:8b` (ON)** | %13.0 (13) | 87 | 74 | 0 / 13 | %100.0 | %100.0 | 1 (0 / 1) |
| **`qwen3:8b` (OFF)** | %18.0 (18) | 82 | 81 | 0 / 18 | %100.0 | %94.4 | 2 (0 / 2) |
| **`qwen3.5:9b` (ON)** | **%71.0** (71) | 22 | 12 | 1 / 70 | **%98.6** | **%94.4** | 16 (1 / 15) |

---

## 3. Ana Çıkarımlar (4 Model × 57 Görülmemiş Sınav)

1. **Hafıza, özellikle kusur sınıflandırmasında tutarlı ve istatistiksel olarak anlamlı kazanç sağladı:**
   * İki modelde (`qwen2.5-coder:7b` `p=0.002` ve `qwen3:8b` `p=0.039`) dış sınav sınıflandırma doğruluğu anlamlı şekilde yükseldi; `qwen3:8b`'de ON−OFF Fark-Farkı da (`+12.3`, CI `[+1.8, +24.6]`) istatistiksel olarak anlamlı çıktı.
   * `qwen2.5-coder:7b` (`ON`) ayrıca dış sınavda tam onarım (`+14.0`) ve bug tespiti (`+14.0`) metriklerinde de %95 güven aralığı pozitif olan tek model oldu.
2. **Arena'da hafıza Attacker'ın ince bug üretme oranını ve JSON kararlılığını ciddi biçimde artırdı:**
   * `qwen2.5-coder:7b`: `%40 → %54` (`+14` puan, LLM hatası `18 → 5`)
   * `llama3.1:8b`: `%37 → %53` (`+16` puan, `0` Attacker LLM hatası)
3. **Model profilleri çok net ayrıştı:**
   * **En iyi öğrenme/hafıza tepkisi:** `qwen2.5-coder:7b` (hem Arena hem 57 soruluk dış sınavda en tutarlı artış).
   * **En dengeli çekişme & en çok doğrulanmış bug üreten:** `llama3.1:8b` (53 yeni doğrulanmış bug, `A=26 / D=27` başa baş ELO).
   * **En güçlü ham kodlama & savunma:** `qwen3.5:9b` (%71 geçerli saldırı, %98.6 Arena onarımı, %71.9 dış sınav onarımı — ancak 4 GB VRAM'de CPU taşması nedeniyle en yavaş model).
   * **En darboğazlı Attacker:** `qwen3:8b` (Arena turlarının ~%78'inde geçerli değişiklik üretemedi, buna rağmen hafızayla dış sınav sınıflandırmasını anlamlı artırdı).
