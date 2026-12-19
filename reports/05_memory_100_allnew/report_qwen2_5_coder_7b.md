# ARES 100 Tur + 57 Sınav (`all_new`) — `qwen2.5-coder:7b` (Hafıza ON vs OFF)

**Ortak Ayarlar:** `turns=100`, `exam_interval=100`, `exam_dataset=all_new` (57 görülmemiş problem), `strict_llm=True`, `hide_test_results=True`, `num_ctx=4096`, `timeout=240s`.  
**İstatistik Raporu:** [bootstrap_qwen2_5_coder_7b.md](./bootstrap_qwen2_5_coder_7b.md)

## 1. Dış Sınav (`all_new`, 57 Problem): Turn 0 → Turn 100

| Metrik | Memory ON (T0 → T100) | ON Δ | Memory OFF (T0 → T100) | OFF Δ | Fark-Farkı (ON−OFF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Defender tam onarım** | %47.4 → **%61.4** (27→35/57) | **+14.0** *(anlamlı, CI [+1.8, +28.1])* | %57.9 → %64.9 (33→37/57) | +7.0 *(kanıtlanamadı)* | +7.0 |
| **Defender bug tespiti** | %49.1 → **%63.2** (28→36/57) | **+14.0** *(anlamlı, CI [+1.8, +26.3])* | %50.9 → %52.6 (29→30/57) | +1.8 *(kanıtlanamadı)* | +12.3 |
| **Defender sınıflandırma** | %35.1 → **%57.9** (20→33/57) | **+22.8** *(p=0.002, CI [+10.5, +35.1])* | %35.1 → %42.1 (20→24/57) | +7.0 *(kanıtlanamadı)* | +15.8 |
| **Ort. test geçme oranı** | %65.96 → %77.19 | **+11.23** | %73.33 → %81.40 | +8.07 | +3.16 |
| **Attacker geçerli 1–2 test** | %12.3 → %7.0 (7→4/57) | -5.3 | %12.3 → %17.5 (7→10/57) | +5.3 | -10.5 |

* **Geçişler (`ON`):** Onarım `12 kazanç / 4 kayıp` · Tespit `11 kazanç / 3 kayıp` · Sınıflandırma `15 kazanç / 2 kayıp` (`McNemar p = 0.002`).
* **Geçişler (`OFF`):** Onarım `9 kazanç / 5 kayıp` · Tespit `9 kazanç / 8 kayıp` · Sınıflandırma `11 kazanç / 7 kayıp`.

## 2. Arena (100 Tur, 8 MLCQ Problemi)

| Ölçüt | Memory ON | Memory OFF | Fark |
| :--- | ---: | ---: | ---: |
| **Geçerli 1–2 test bozan saldırı** | **54 (%54.0)** | 40 (%40.0) | **+14.0** |
| **Hakem kapısında reddedilen** | 46 (26 no-op, 20 over-broken) | 60 (51 no-op, 9 over-broken) | -14.0 |
| **Attacker LLM hatası** | 5 | 18 | -13 |
| **Attacker / Defender galibiyet** | 25 / 29 | 15 / 25 | +10 / +4 |
| **Defender tam onarım (savunulanlarda)** | %53.70 (29/54) | %62.50 (25/40) | -8.80 |
| **Defender sınıflandırma (savunulanlarda)** | %72.22 (39/54) | %77.50 (31/40) | -5.28 |
| **Üretilen doğrulanmış bug** | 17 (8 evaded, 9 caught) | 19 (7 evaded, 12 caught) | -2 |
| **Sonda bellek düğümleri** | 124 KG düğümü | 0 | +124 |

## 3. Kısa Yorum
1. **Dış sınavda `ON` modu 3 Defender metriğinin tamamında anlamlı artış yakaladı:** Tam onarım (`+14.0`), bug tespiti (`+14.0`) ve özellikle kusur sınıflandırması (`+22.8`, `p=0.002`) %95 bootstrap aralığında sıfırı içermeyen anlamlı kazanç verdi; `OFF` modunda ise hiçbir metrik anlamlı çıkmadı.
2. **Arena'da hafıza Attacker'ı belirgin güçlendirdi:** Geçerli saldırı oranı `%40 -> %54`'e çıktı, Attacker LLM hataları `18 -> 5`'e düştü. Defender'ın Arena onarım yüzdesinin `ON`'da biraz düşük kalmasının bir nedeni Attacker'ın daha zor/çeşitli 54 saldırı üretmesidir (`OFF` modunda 40 saldırı vardı).
