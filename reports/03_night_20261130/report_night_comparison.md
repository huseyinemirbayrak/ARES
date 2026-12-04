# ARES Gece Koşusu — 4 model karşılaştırması

Ayarlar: 68 tur, sınav her 34 turda, num_ctx=6144, sıfırdan hafıza, hakem kapısı açık. Başlangıç 2026-11-30T00:28:36.

## Arena

| Model | Durum | Süre | A/D/Ber/Red | Geçerli saldırı | LLM hatası | Defender onarım* | Sınıflandırma* | ELO A/D |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| qwen2.5-coder:7b | done | 42 dk | 9/2/0/57 | %16.18 | 0 | %18.18 | %27.27 | 823.48 / 1017.25 |
| llama3.1:8b | done | 65 dk | 8/7/0/53 | %22.06 | 0 | %46.67 | %60.00 | 855.12 / 1079.98 |
| qwen3:8b | done | 102 dk | 7/2/0/59 | %13.24 | 0 | %22.22 | %33.33 | 863.10 / 1048.99 |
| qwen3.5:9b | done | 251 dk | 2/8/0/31 | %14.71 | 27 | %80.00 | %60.00 | 933.30 / 1223.56 |

*Sadece Defender'a giden (hakem kapısını geçen) turlarda.

## Ana sınav: ilk → son

| Model | Tam onarım ilk | Tam onarım son | Fark | Bug tespiti farkı | Yanlış alarm ilk → son |
| :--- | ---: | ---: | ---: | ---: | :--- |
| qwen2.5-coder:7b | %16.67 | %33.33 | +16.66 | +0.00 | %33.33 → %50.00 |
| llama3.1:8b | %33.33 | %33.33 | +0.00 | +16.67 | %83.33 → %66.67 |
| qwen3:8b | %66.67 | %50.00 | -16.67 | +16.67 | %66.67 → %66.67 |
| qwen3.5:9b | %83.33 | %83.33 | +0.00 | +16.67 | %16.67 → %16.67 |

Model raporları: [qwen2.5-coder:7b](report_night_qwen2_5_coder_7b.md) · [llama3.1:8b](report_night_llama3_1_8b.md) · [qwen3:8b](report_night_qwen3_8b.md) · [qwen3.5:9b](report_night_qwen3_5_9b.md)
