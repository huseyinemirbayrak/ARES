# ARES Tam Ölçekli Rapor — `qwen2.5-coder:7b` (68 Tur)

**Kurulum:** Attacker = Defender = `qwen2.5-coder:7b` · `strict_llm=True` · `hide_test_results=True` · `--fresh-memory` · `num_ctx=4096` · Arena = 68 problem (8 MLCQ + 40 QuixBugs + 12 Agent-Green + 5 CleanVul + 3 Custom, 340 test) · Ana sınav = `external_exam_benchmark.json` (6 problem) Turn 0 / 34 / 68 · Süre: **2757 sn (~46 dk)**.
Ham veri: `outputs/llm_full_68/qwen2_5_coder_7b/scoreboard_summary.json`, `outputs/llm_full_68/qwen2_5_coder_7b/pre_post_comparison.md`, `generated_datasets/llm_full_68/qwen2_5_coder_7b/generated_exam_benchmark.json`.

> [!WARNING]
> Bu koşuda ana sınavda **iyileşme görülmedi**: Turn 0 → Turn 68 arası tam onarım `%33.33 → %16.67` (1 problem kaybı, `EXAM-TD-103`). Önceki 8 turluk koşudaki artış bu uzun koşuda **tekrarlanmadı**; 6 problemlik sınavda 1 problem = 16.67 puan olduğundan 8 turluk sonuç büyük olasılıkla gürültüydü.

## Ana Sınav (6 problem)

| Metrik | Turn 0 | Turn 34 | Turn 68 | Δ (0→68) |
| :--- | ---: | ---: | ---: | ---: |
| Defender tam onarım | %33.33 | %33.33 | %16.67 | -%16.66 |
| Defender bug tespiti | %33.33 | %33.33 | %16.67 | -%16.66 |
| Sınıflandırma doğruluğu | %33.33 | %33.33 | %16.67 | -%16.66 |
| Ort. test geçme | %86.67 | %86.67 | %83.33 | -%3.34 |
| Attacker geçerli 1–2 test oranı | %33.33 | %33.33 | %50.00 | +%16.67 |
| Bellek KG düğümü | 0 | 93 | 166 | +166 |

Geçişler: `EXAM-TD-101` her zaman çözüldü · `EXAM-TD-103` **regresyon** · `102, 104, 105, 106` hiç çözülmedi (hepsinde Defender kodu `clean` sandı, 4/5 test).

## Arena (68 tur)
- **Skor:** Attacker 7 · Defender 48 · Beraberlik 13 · Final ELO 1101.98 / 1298.02
- **Saldırı geçerliliği:** geçerli 1–2 test = **10 (%14.7)** · no-op = 45 · aşırı kırma (>2) = 13
- **Defender:** tam onarım 48/68 (%70.6) · doğru sınıflandırma 43/68 (%63.2)
- **LLM hataları:** Attacker strict-fail 12 · Defender 1

| Set | Tur | Geçerli saldırı | Attacker galibiyeti | Defender tam onarım |
| :--- | --: | --: | --: | --: |
| MLCQ | 8 | 3 | 3 | 5 |
| QuixBugs | 40 | 5 | 2 | 29 |
| Agent-Green | 12 | 0 | 0 | 12 |
| CleanVul | 5 | 1 | 1 | 1 |
| Custom | 3 | 1 | 1 | 1 |

## Üretilen doğrulanmış bug veriseti
**10 bug** (7 Defender'ı yendi, 3 yakalandı); 58 mutasyon reddedildi (33 çok az kırma, 13 çok fazla kırma, 12 AST-aynı). `--validate-dataset`: 10/10 temiz kod geçiyor.
Örnekler: `max_subarray_sum` (1/5), `allocate_fifo_inventory` (2/5), `find_in_sorted` (1/5), `sqrt` (2/5), `escape_link` (1/5), `apply_loyalty_bonus` (1/5). Defekt dağılımı: off_by_one 3, precision 3, negative_or_zero 2, state_accumulation 2.

## Yorum
Savunma tarafı bu modelde en çok **bug'ı kaçırma** (`clean` deme) ile kaybediyor; hafıza büyüse de (166 düğüm) sınavda fayda görülmedi. Attacker sınav tarafında hafif iyileşti (`%33 → %50`, 6 problemde 2 problemlik fark).
