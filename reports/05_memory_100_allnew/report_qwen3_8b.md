# ARES 100 Tur + 57 Sınav (`all_new`) — `qwen3:8b` (Hafıza ON vs OFF)

**Ortak Ayarlar:** `turns=100`, `exam_interval=100`, `exam_dataset=all_new` (57 görülmemiş problem), `strict_llm=True`, `hide_test_results=True`, `think=False`, `num_ctx=4096`, `timeout=240s`.  
**İstatistik Raporu:** [bootstrap_qwen3_8b.md](./bootstrap_qwen3_8b.md)

## 1. Dış Sınav (`all_new`, 57 Problem): Turn 0 → Turn 100

| Metrik | Memory ON (T0 → T100) | ON Δ | Memory OFF (T0 → T100) | OFF Δ | Fark-Farkı (ON−OFF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Defender tam onarım** | %61.4 → %61.4 (35→35/57) | 0.0 | %57.9 → %57.9 (33→33/57) | 0.0 | 0.0 |
| **Defender bug tespiti** | %54.4 → %61.4 (31→35/57) | +7.0 | %50.9 → %54.4 (29→31/57) | +3.5 | +3.5 |
| **Defender sınıflandırma** | %38.6 → **%50.9** (22→29/57) | **+12.3** *(p=0.039, CI [+3.5, +22.8])* | %40.4 → %40.4 (23→23/57) | 0.0 | **+12.3** *(anlamlı, CI [+1.8, +24.6])* |
| **Ort. test geçme oranı** | %78.60 → %77.19 | -1.41 | %78.25 → %78.25 | 0.0 | -1.41 |
| **Attacker geçerli 1–2 test** | %7.0 → %8.8 (4→5/57) | +1.8 | %7.0 → %14.0 (4→8/57) | +7.0 *(CI [+1.8, +14.0])* | -5.3 |

* **Geçişler (`ON`):** Onarım `5 kazanç / 5 kayıp` · Tespit `7 kazanç / 3 kayıp` · Sınıflandırma `8 kazanç / 1 kayıp` (`McNemar p = 0.039`).
* **Geçişler (`OFF`):** Onarım `5 kazanç / 5 kayıp` · Tespit `4 kazanç / 2 kayıp` · Sınıflandırma `2 kazanç / 2 kayıp`.

## 2. Arena (100 Tur, 8 MLCQ Problemi)

| Ölçüt | Memory ON | Memory OFF | Fark |
| :--- | ---: | ---: | ---: |
| **Geçerli 1–2 test bozan saldırı** | 13 (%13.0) | 18 (%18.0) | -5.0 |
| **Hakem kapısında reddedilen (hepsi no-op)** | 87 | 82 | +5.0 |
| **Attacker LLM hatası** | 74 | 81 | -7 |
| **Attacker / Defender galibiyet** | 0 / 13 | 0 / 18 | 0 / -5 |
| **Defender tam onarım (savunulanlarda)** | **%100.0** (13/13) | **%100.0** (18/18) | 0.0 |
| **Defender sınıflandırma (savunulanlarda)** | **%100.0** (13/13) | %94.44 (17/18) | +5.56 |
| **Üretilen doğrulanmış bug** | 1 (0 evaded, 1 caught) | 2 (0 evaded, 2 caught) | -1 |
| **Sonda bellek düğümleri** | 38 KG düğümü | 0 | +38 |

## 3. Kısa Yorum
1. **Dış sınavda istatistiksel olarak anlamlı Fark-Farkı (DiD):** `qwen3:8b` yalnızca `ON` modunda sınıflandırmasını `%38.6 -> %50.9`'a (`+12.3` puan, `p=0.039`) çıkardı; `OFF` modu sıfır değişim (`%40.4 -> %40.4`) gösterdiği için **Fark-Farkı `+12.3` (`%95 CI [+1.8, +24.6]`) istatistiksel olarak anlamlı** çıktı.
2. **Arena'da Attacker darboğazı:** `qwen3:8b` (`think=False`) 100 turun 74'ünde (`ON`) ve 81'inde (`OFF`) geçerli saldırı üretemedi (çoğu AST-aynı / no-op reddi). Buna karşılık savunulan az sayıdaki turun tamamında (`13/13` ve `18/18`) Defender %100 onarım yaptı.
