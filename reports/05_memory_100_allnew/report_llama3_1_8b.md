# ARES 100 Tur + 57 Sınav (`all_new`) — `llama3.1:8b` (Hafıza ON vs OFF)

**Ortak Ayarlar:** `turns=100`, `exam_interval=100`, `exam_dataset=all_new` (57 görülmemiş problem), `strict_llm=True`, `hide_test_results=True`, `num_ctx=4096`, `timeout=240s`.  
**İstatistik Raporu:** [bootstrap_llama3_1_8b.md](./bootstrap_llama3_1_8b.md)

## 1. Dış Sınav (`all_new`, 57 Problem): Turn 0 → Turn 100

| Metrik | Memory ON (T0 → T100) | ON Δ | Memory OFF (T0 → T100) | OFF Δ | Fark-Farkı (ON−OFF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Defender tam onarım** | %40.4 → %43.9 (23→25/57) | **+3.5** | %33.3 → %28.1 (19→16/57) | -5.3 | **+8.8** *(kanıtlanamadı)* |
| **Defender bug tespiti** | %70.2 → %70.2 (40→40/57) | 0.0 | %59.6 → %66.7 (34→38/57) | +7.0 | -7.0 *(kanıtlanamadı)* |
| **Defender sınıflandırma** | %40.4 → %50.9 (23→29/57) | **+10.5** | %35.1 → %29.8 (20→17/57) | -5.3 | **+15.8** *(kanıtlanamadı)* |
| **Ort. test geçme oranı** | %62.46 → %60.35 | -2.11 | %56.84 → %50.18 | -6.66 | +4.55 |
| **Attacker geçerli 1–2 test** | %17.5 → %14.0 (10→8/57) | -3.5 | %14.0 → %24.6 (8→14/57) | +10.5 | -14.0 *(kanıtlanamadı)* |

* **Geçişler (`ON`):** Onarım `11 kazanç / 9 kayıp` · Tespit `8 kazanç / 8 kayıp` · Sınıflandırma `17 kazanç / 11 kayıp`.
* **Geçişler (`OFF`):** Onarım `7 kazanç / 10 kayıp` · Tespit `10 kazanç / 6 kayıp` · Sınıflandırma `7 kazanç / 10 kayıp`.

## 2. Arena (100 Tur, 8 MLCQ Problemi)

| Ölçüt | Memory ON | Memory OFF | Fark |
| :--- | ---: | ---: | ---: |
| **Geçerli 1–2 test bozan saldırı** | **53 (%53.0)** | 37 (%37.0) | **+16.0** |
| **Hakem kapısında reddedilen** | 47 (29 no-op, 18 over-broken) | 63 (42 no-op, 20 over-broken, 1 syntax) | -16.0 |
| **Attacker LLM hatası** | **0** | 2 | -2 |
| **Attacker / Defender galibiyet** | 26 / 27 | 22 / 15 | +4 / +12 |
| **Defender tam onarım (savunulanlarda)** | **%50.94** (27/53) | %40.54 (15/37) | **+10.40** |
| **Defender sınıflandırma (savunulanlarda)** | %66.04 (35/53) | %70.27 (26/37) | -4.23 |
| **Üretilen doğrulanmış bug** | 24 (11 evaded, 13 caught) | 29 (19 evaded, 10 caught) | -5 |
| **Sonda bellek düğümleri** | 127 KG düğümü | 0 | +127 |

## 3. Kısa Yorum
1. **Arena'da her iki ajan da hafızadan yararlandı:** `ON` modunda geçerli saldırı oranı `%37 -> %53`'e (`+16` puan) çıkarken, Defender'ın savunulan turlardaki tam onarımı da `%40.5 -> %50.9`'a (`+10.4` puan) yükseldi; LLM hatası neredeyse sıfırlandı (`0` Attacker hatası).
2. **Dış sınavda yön `ON` lehine ama istatistiksel olarak kanıtlanamadı:** `ON` modunda onarım `+3.5`, sınıflandırma `+10.5` artarken `OFF` modunda ikisi de `-5.3` düştü (`DiD +8.8` ve `+15.8`), ancak 57 problemdeki kazanç/kayıp gürültüsü geniş olduğu için güven aralığı sıfırı içeriyor.
