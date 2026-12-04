# ARES Tam Ölçekli Karşılaştırma — 4 LLM × 68 Tur

Her model kendi başına Attacker **ve** Defender olarak, 68 Arena problemi (340 test) üzerinde `strict_llm`, `hide_test_results` ile; ana sınav (`external_exam_benchmark.json`, 6 problem) Turn 0 / 34 / 68'de koşuldu. Model raporları: [qwen2.5-coder:7b](./report_full68_qwen2_5_coder_7b.md) · [llama3.1:8b](./report_full68_llama3_1_8b.md) · [qwen3:8b](./report_full68_qwen3_8b.md) · [qwen3.5:9b](./report_full68_qwen3_5_9b.md)

## Ana sınav: Turn 0 → Turn 68 (Defender tam onarım)

| Model | Turn 0 | Turn 34 | Turn 68 | Δ | Bug tespiti Δ | Test geçme Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-coder:7b | %33.33 | %33.33 | %16.67 | -%16.66 | -%16.66 | -%3.34 |
| llama3.1:8b | %66.67 | %33.33 | %50.00 | -%16.67 | -%16.66 | +%3.33 |
| qwen3:8b | %83.33 | %50.00 | %33.33 | -%50.00 | -%33.33 | -%20.00 |
| qwen3.5:9b | %83.33 | %83.33 | %66.67 | -%16.66 | 0 | -%3.34 |

## Arena özeti (68 tur)

| Model | A/D/Ber | Final ELO (A/D) | Geçerli saldırı | Defender onarım | Sınıflandırma | Attacker LLM hatası | Süre |
| :--- | :--- | :--- | --: | --: | --: | --: | --: |
| qwen2.5-coder:7b | 7/48/13 | 1102 / 1298 | 10 (%14.7) | %70.6 | %63.2 | 12 | 46 dk |
| llama3.1:8b | 8/30/30 | 1170 / 1230 | **14 (%20.6)** | %44.1 | %32.4 | **5** | 65 dk |
| qwen3:8b | 7/46/15 | 1108 / 1292 | 8 (%11.8) | %67.6 | %48.5 | 41 | 118 dk |
| qwen3.5:9b | 3/59/6 | 1009 / 1391 | 12 (%17.6) | **%86.8** | **%69.1** | 40 (+25 Def.) | 181 dk |

## Üretilen doğrulanmış bug verisetleri (hepsi 1–2 test kıran, %100 doğrulama geçti)

| Model | Bug | Defender'ı yenen | Yakalanan | Reddedilen |
| :--- | --: | --: | --: | --: |
| qwen2.5-coder:7b | 10 | 7 | 3 | 58 |
| llama3.1:8b | **14** | 8 | 6 | 54 |
| qwen3:8b | 8 | 7 | 1 | 60 |
| qwen3.5:9b | 12 | 3 | 9 | 56 |
| **Toplam** | **44** | 25 | 19 | 228 |

## Dürüst değerlendirme

> [!IMPORTANT]
> **Hiçbir modelde ana sınavda net bir "oyunla öğrenme" kazancı görülmedi.** Tam onarım 4 modelde de düştü veya sabit kaldı. Önceki 8 turluk raporlardaki bazı artışlar (özellikle `qwen2.5-coder:7b`) bu uzun koşuda tekrar etmedi; yani 8 turluk sonuçlar büyük olasılıkla örneklem gürültüsüydü.

1. **Örneklem çok küçük:** Sınavda 6 problem var; 1 problem = 16.67 puan. Yalnızca 1 tekrar koşu (Attacker sıcaklığı 0.7) olduğu için bu farkların çoğu istatistiksel olarak anlamlı değil.
2. **Gürültü kaynakları:** `qwen3:8b` ve `qwen3.5:9b` turlarının büyük kısmında Attacker LLM çıktısı geçersizdi (strict modda temiz koda dönüp no-op sayıldı); `qwen3.5:9b` ayrıca boş JSON / HTTP 400-500 hatalarıyla Defender turlarında da kesintiye uğradı. Bu turlar öğrenme sinyali üretmedi.
3. **Olası neden hipotezleri (test edilmedi):** (a) Bellek büyüdükçe prompt uzuyor ve küçük bağlam penceresinde (3–4k) kırpılma/dikkat dağılması oluşabilir; (b) belleğe giren çok sayıda "no-op / clean" dersi Defender'ı temiz kodu gereksiz değiştirmeye veya gerçek bug'ı kaçırmaya itebilir. İkisini doğrulamak için bellek kapalı/açık A/B koşusu gerekir.
4. **Net olumlu bulgular:** Pipeline 68 problemde 4 modelle kesintisiz çalıştı; **44 benzersiz, Hakem tarafından doğrulanmış 1–2 test kıran bug** toplandı; `llama3.1:8b` en dengeli rakip ve en çok bug üreten, `qwen3.5:9b` en güçlü savunucu, `qwen3:8b` kaçış oranı en yüksek bug'ları üretti.

## Önerilen sonraki adımlar
- Bellek **kapalı** (kontrol) vs. açık A/B koşusu ile öğrenmenin gerçekten bellekten gelip gelmediğini ölçmek.
- Sınavı büyütmek (ör. 20+ problem) ve her model için ≥3 tekrar koşu.
- Strict-fail turlarını (Attacker LLM hatası) istatistikten ayırmak veya yeniden denemek.
