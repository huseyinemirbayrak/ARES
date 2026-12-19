# ARES 100 Tur + 57 Sınav (`all_new`) — `qwen3.5:9b` (Yalnızca Memory ON)

**Ortak Ayarlar:** `turns=100`, `exam_interval=100`, `exam_dataset=all_new` (57 görülmemiş problem), `strict_llm=True`, `hide_test_results=True`, `think=False`, `num_ctx=4096`, `timeout=240s`.  
**Durum Notu:** `Memory: ON` koşusu 100 tur ve Turn 0 / Turn 100 sınavlarıyla tamamen tamamlandı. `Memory: OFF` koşusu 4 GB VRAM üzerindeki `%43 CPU / %57 GPU` taşması nedeniyle ~9 saat ek süre gerektirdiği için Turn 0 sınavı ortasında kullanıcı isteğiyle iptal edildi; bu nedenle bu modelde `ON vs OFF` kontrol karşılaştırması yoktur.  
**İstatistik Raporu:** [bootstrap_qwen3_5_9b.md](./bootstrap_qwen3_5_9b.md)

## 1. Dış Sınav (`all_new`, 57 Problem): Turn 0 → Turn 100 (`Memory ON`)

| Metrik | Turn 0 | Turn 100 | Değişim (Δ) | %95 Bootstrap CI | Kazanç / Kayıp | McNemar p | Sonuç |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Defender tam onarım** | **%71.9** (41/57) | **%70.2** (40/57) | -1.8 | [-14.0, +10.5] | 6 / 7 | 1.000 | kanıtlanamadı |
| **Defender bug tespiti** | %63.2 (36/57) | %68.4 (39/57) | +5.3 | [-10.5, +21.1] | 12 / 9 | 0.664 | kanıtlanamadı |
| **Defender sınıflandırma** | %49.1 (28/57) | %45.6 (26/57) | -3.5 | [-21.1, +14.0] | 11 / 13 | 0.839 | kanıtlanamadı |
| **Ort. test geçme oranı** | %82.81 | **%83.16** | +0.35 | — | — | — | — |
| **Attacker geçerli 1–2 test** | **%22.8** (13/57) | **%21.1** (12/57) | -1.8 | [-12.3, +8.8] | 4 / 5 | 1.000 | kanıtlanamadı |

## 2. Arena (100 Tur, 8 MLCQ Problemi — `Memory ON`)

| Ölçüt | `qwen3.5:9b` (Memory ON) |
| :--- | ---: |
| **Geçerli 1–2 test bozan saldırı** | **71 (%71.0)** |
| **Hakem kapısında reddedilen** | 22 (22 no-op, 7 over-broken) |
| **Attacker LLM hatası (tur bazlı)** | 12 (7 başarısız tur) |
| **Attacker / Defender galibiyet** | 1 / **70** *(ELO: 857.22 / 1417.27)* |
| **Defender tam onarım (savunulanlarda)** | **%98.59** (70/71) |
| **Defender sınıflandırma (savunulanlarda)** | **%94.37** (67/71) |
| **Üretilen doğrulanmış bug** | 16 (1 evaded, 15 caught) |
| **Sonda bellek düğümleri** | 121 KG düğümü |

## 3. Kısa Yorum
1. **4 model arasında en yüksek ham yetenek:** `qwen3.5:9b` hem dış sınavda (`%71.9` / `%70.2` tam onarım, `%83.2` test geçme, `%22.8` / `%21.1` Attacker geçerliliği) hem de Arena'da (**%71** geçerli ince saldırı, **%98.59** savunulan turlarda tam onarım, `1417` Defender ELO) açık ara en yüksek skorlara ulaştı.
2. **Dış sınavda T0 → T100 değişimi:** Baz seviyesi zaten %71.9 ile çok yüksek olduğu için 100 tur sonunda dış sınavda ek anlamlı artış görülmedi; ancak `OFF` kontrol koşusu iptal edildiği için hafızanın `OFF`'a kıyasla düşüşü engelleyip engellemediği bu modelde test edilemedi.
