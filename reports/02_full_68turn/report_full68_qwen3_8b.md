# ARES Tam Ölçekli Rapor — `qwen3:8b` (68 Tur)

**Kurulum:** Attacker = Defender = `qwen3:8b` (`think=False`) · `strict_llm=True` · `hide_test_results=True` · `--fresh-memory` · `num_ctx=4096` · 68 Arena problemi (340 test) · Ana sınav Turn 0 / 34 / 68 · Süre: **7086 sn (~118 dk)**.
Ham veri: `outputs/llm_full_68/qwen3_8b/scoreboard_summary.json`, `outputs/llm_full_68/qwen3_8b/pre_post_comparison.md`, `generated_datasets/llm_full_68/qwen3_8b/generated_exam_benchmark.json`.

> [!WARNING]
> **Ana sınavda en büyük düşüş:** tam onarım `%83.33 → %33.33`, bug tespiti `%100 → %66.67`. Ayrıca Attacker turlarının **41/68'i (%60)** strict-LLM hatasıyla (geçerli kod/değişiklik üretememe) boşa gitti.

## Ana Sınav (6 problem)

| Metrik | Turn 0 | Turn 34 | Turn 68 | Δ (0→68) |
| :--- | ---: | ---: | ---: | ---: |
| Defender tam onarım | %83.33 | %50.00 | %33.33 | -%50.00 |
| Defender bug tespiti | %100.00 | %100.00 | %66.67 | -%33.33 |
| Sınıflandırma doğruluğu | %66.67 | %66.67 | %33.33 | -%33.34 |
| Ort. test geçme | %96.67 | %80.00 | %76.67 | -%20.00 |
| Attacker geçerli 1–2 test oranı | %16.67 | %16.67 | %16.67 | 0 |
| Bellek KG düğümü | 0 | 89 | 164 | +164 |

Geçişler: `101`, `104` hep çözüldü · `102`, `103`, `106` **regresyon** (örn. `102`: 5/5 → 1/5, `103`: 5/5 → 1/5 (T34) → 4/5) · `105` çözülemedi. Düşüş hafıza büyüdükçe tırmanıyor (T0 > T34 > T68), bu da onarım kalitesinin bellek/prompt büyümesiyle bozulduğuna dair bir şüphe doğuruyor (doğrulanmadı).

## Arena (68 tur)
- **Skor:** Attacker 7 · Defender 46 · Beraberlik 15 · Final ELO 1107.63 / 1292.37
- **Saldırı geçerliliği:** geçerli **8 (%11.8)** · no-op 51 · aşırı kırma 9
- **Defender:** tam onarım 46/68 (%67.6) · doğru sınıflandırma 33/68 (%48.5)
- **LLM hataları:** Attacker strict-fail **41** · Defender 3

| Set | Tur | Geçerli saldırı | Attacker galibiyeti | Defender tam onarım | Attacker LLM hatası |
| :--- | --: | --: | --: | --: | --: |
| MLCQ | 8 | 1 | 0 | 6 | 7 |
| QuixBugs | 40 | 5 | 5 | 28 | 27 |
| Agent-Green | 12 | 2 | 2 | 8 | 3 |
| CleanVul | 5 | 0 | 0 | 2 | 2 |
| Custom | 3 | 0 | 0 | 2 | 2 |

## Üretilen doğrulanmış bug veriseti
**8 bug** (7 Defender'ı yendi, 1 yakalandı = **%87.5 kaçış**, 4 modelin en yüksek oranı); 60 reddedildi (41 AST-aynı, 10 çok az, 9 çok fazla). Doğrulama 8/8 geçiyor. Bug'lar: `max_subarray_sum`, `find_first_in_sorted`, `quicksort`, `rpn_eval` (2/5), `shunting_yard` (2/5), `depth_first_search`, `extract_code_from_response`, `extract_vulnerability_decision`.

## Yorum
Az sayıda ama Defender'ı yüksek oranda yenen (kaliteli) bug üretti. Fakat Attacker'ın %60 hata oranı verimliliği ciddi düşürüyor ve Defender'ın sınavdaki gerilemesi bu modelde en belirgin.
