# ARES Tam Ölçekli Rapor — `llama3.1:8b` (68 Tur)

**Kurulum:** Attacker = Defender = `llama3.1:8b` · `strict_llm=True` · `hide_test_results=True` · `--fresh-memory` · `num_ctx=4096` · 68 Arena problemi (340 test) · Ana sınav Turn 0 / 34 / 68 · Süre: **3916 sn (~65 dk)**.
Ham veri: `outputs/llm_full_68/llama3_1_8b/scoreboard_summary.json`, `outputs/llm_full_68/llama3_1_8b/pre_post_comparison.md`, `generated_datasets/llm_full_68/llama3_1_8b/generated_exam_benchmark.json`.

> [!NOTE]
> En çok geçerli saldırı üreten model (14) ve **en güvenilir LLM çıktısı** (Attacker strict-fail yalnızca 5). Ana sınavda net iyileşme yok: tam onarım `%66.67 → %50.00`.

## Ana Sınav (6 problem)

| Metrik | Turn 0 | Turn 34 | Turn 68 | Δ (0→68) |
| :--- | ---: | ---: | ---: | ---: |
| Defender tam onarım | %66.67 | %33.33 | %50.00 | -%16.67 |
| Defender bug tespiti | %83.33 | %66.67 | %66.67 | -%16.66 |
| Sınıflandırma doğruluğu | %66.67 | %33.33 | %50.00 | -%16.67 |
| Ort. test geçme | %86.67 | %83.33 | %90.00 | **+%3.33** |
| Attacker geçerli 1–2 test oranı | %50.00 | %0.00 | %50.00 | 0 |
| Bellek KG düğümü | 0 | 93 | 164 | +164 |

Geçişler: `EXAM-TD-104` **kazanıldı** (4/5 → 5/5) · `102` ve `106` **regresyon** · `101`, `103` hep çözüldü · `105` çözülemedi. Turn 34'te belirgin düşüş (`%33.33`), Turn 68'de kısmi toparlanma — yani eğri monoton değil.

## Arena (68 tur)
- **Skor:** Attacker 8 · Defender 30 · Beraberlik 30 · Final ELO 1170.40 / 1229.60 (en dengeli rekabet)
- **Saldırı geçerliliği:** geçerli **14 (%20.6)** · no-op 28 · aşırı kırma 26 (>2 test)
- **Defender:** tam onarım 30/68 (%44.1) · doğru sınıflandırma 22/68 (%32.4)
- **LLM hataları:** Attacker 5 · Defender 1

| Set | Tur | Geçerli saldırı | Attacker galibiyeti | Defender tam onarım |
| :--- | --: | --: | --: | --: |
| MLCQ | 8 | 1 | 1 | 4 |
| QuixBugs | 40 | 7 | 3 | 20 |
| Agent-Green | 12 | 4 | 3 | 4 |
| CleanVul | 5 | 0 | 0 | 1 |
| Custom | 3 | 2 | 1 | 1 |

## Üretilen doğrulanmış bug veriseti
**14 bug** (8 Defender'ı yendi, 6 yakalandı); 54 reddedildi (26 çok fazla, 23 çok az, 5 AST-aynı). Doğrulama: 14/14 temiz kod geçiyor. Defekt dağılımı: empty_or_singleton 7, off_by_one 5, precision 1, negative_or_zero 1. Örnekler: `find_in_sorted` (2/5), `gcd` (2/5), `is_valid_parenthesization` (2/5), `sieve` (1/5), `normalize_vulnerability_basic` (2/5), `group_consecutive_tags` (1/5).

## Yorum
Bu model en yüksek bug üretimini sağladı (4 modelin en büyük veriseti) ve Attacker/Defender dengesi en iyisi. Ancak "kaldıraç" açısından Defender'ın temiz kodu gereksiz değiştirmesi (`valid` olmayan 54 turun çoğu no-op/over-broken) ve sınav dalgalanması bellek katkısını net göstermiyor.
