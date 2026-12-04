# ARES Tam Ölçekli Rapor — `qwen3.5:9b` (68 Tur)

**Kurulum:** Attacker = Defender = `qwen3.5:9b` (`think=False`) · `strict_llm=True` · `hide_test_results=True` · `--fresh-memory` · `num_ctx=3072` · 68 Arena problemi (340 test) · Ana sınav Turn 0 / 34 / 68 · Süre: **10871 sn (~181 dk)**.
Ham veri: `outputs/llm_full_68/qwen3_5_9b/scoreboard_summary.json`, `outputs/llm_full_68/qwen3_5_9b/pre_post_comparison.md`, `generated_datasets/llm_full_68/qwen3_5_9b/generated_exam_benchmark.json`.

> [!WARNING]
> **Güvenilirlik uyarısı:** Bu model donanımda (hibrit CPU/GPU) kararsızdı: Attacker 40/68, Defender **25/68** turda LLM hatası (boş/geçersiz JSON, `HTTP 400/500`). Bu yüzden sonuçlar modelin saf yeteneğinden çok altyapı gürültüsünü de yansıtıyor; bazı turlar 180–400 sn sürdü.

## Ana Sınav (6 problem)

| Metrik | Turn 0 | Turn 34 | Turn 68 | Δ (0→68) |
| :--- | ---: | ---: | ---: | ---: |
| Defender tam onarım | %83.33 | %83.33 | %66.67 | -%16.66 |
| Defender bug tespiti | %83.33 | %100.00 | %83.33 | 0 |
| Sınıflandırma doğruluğu | %83.33 | %66.67 | %66.67 | -%16.66 |
| Ort. test geçme | %96.67 | %90.00 | %93.33 | -%3.34 |
| Attacker geçerli 1–2 test oranı | %50.00 | %50.00 | %33.33 | -%16.67 |
| Bellek KG düğümü | 0 | 91 | 164 | +164 |

Geçişler: `101–104` hep çözüldü · `106` **regresyon** · `105` çözülemedi ama **tespit kazanıldı** (Turn 0'da `clean` → sonra kusurlu olarak tespit). Turn 34'te tespit `%100`'e çıktı fakat Turn 68'de geri düştü.

## Arena (68 tur)
- **Skor:** Attacker 3 · Defender **59** · Beraberlik 6 · Final ELO 1009.07 / 1390.93
- **Saldırı geçerliliği:** geçerli 12 (%17.6) · no-op 50 · aşırı kırma 6
- **Defender:** tam onarım **59/68 (%86.8)** (en yüksek) · doğru sınıflandırma 47/68 (%69.1)
- **LLM hataları:** Attacker 40 · Defender 25

| Set | Tur | Geçerli saldırı | Attacker galibiyeti | Defender tam onarım | Attacker LLM hatası |
| :--- | --: | --: | --: | --: | --: |
| MLCQ | 8 | 4 | 0 | 8 | 3 |
| QuixBugs | 40 | 3 | 3 | 32 | 24 |
| Agent-Green | 12 | 3 | 0 | 12 | 8 |
| CleanVul | 5 | 0 | 0 | 4 | 4 |
| Custom | 3 | 2 | 0 | 3 | 1 |

## Üretilen doğrulanmış bug veriseti
**12 bug** (3 Defender'ı yendi, 9 yakalandı = %25 kaçış); 56 reddedildi (40 AST-aynı, 10 çok az, 6 çok fazla). Doğrulama 12/12 geçiyor. Defekt dağılımı: negative_or_zero 4, empty_or_singleton 3, off_by_one 2, state_accumulation 2, tie_breaker 1. Örnekler: `max_subarray_sum` (2/5), `compare_semver` (2/5), `sieve` (2/5), `minimum_spanning_tree` (2/5), `format_string`, `find_peak_altitude`.

## Yorum
Arena'da en güçlü savunucu (%86.8 onarım) ve 4 model arasında sınav Turn 0 başlangıcı en yüksek; buna karşın Turn 68'de yine bir problem kaybetti. Güvenilmez JSON/HTTP hataları nedeniyle bu modelin gerçek performansı için daha kararlı bir çalışma ortamında (örn. daha büyük VRAM veya `num_ctx` ayarı) tekrar koşu önerilir.
