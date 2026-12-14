# ARES Hafıza Açık vs Kapalı (kontrol) — 100 tur, qwen3.5:9b

Tarih: 2026-12-14. Tek fark `--memory-mode on|off`; model, arena sırası, sınav, hakem ve ayarlar aynı.
Kapalı modda prompt'lara hiç hafıza girmedi, hafızaya hiçbir şey yazılmadı (sonda 0 KG düğümü, 0 episode).

## Özet

| | Hafıza AÇIK | Hafıza KAPALI | Fark | p (iki oran z-testi) |
|---|---:|---:|---:|---:|
| Geçerli 1-2 test bozan saldırı (arena, 100 tur) | %71 | %47 | +24 | 0.0006 |
| Attacker LLM hatası (kullanılamaz çıktı) | 9 | 22 | -13 | 0.011 |
| Hakem kapısında reddedilen | 20 | 31 | -11 | 0.07 |
| Defender sınıflandırma (savunulan turlar) | %91.5 (65/71) | %76.6 (36/47) | +15 | 0.02 |
| Defender tam onarım (savunulan turlar) | %93.0 (66/71) | %89.4 (42/47) | +4 | 0.49 |
| Dış sınav, Defender birleşik puan T0→T100 | 69→75 (+6) | 71→66 (−5) | +11 | — |
| Dış sınav, Defender tam onarım T0→T100 | 70→78 (+8) | 70→68 (−2) | +10 | 0.26 (T100'de 39/50 vs 34/50) |
| Dış sınav, Attacker geçerli saldırı T0→T100 | 34→46 (+12) | 40→38 (−2) | +14 | — |
| Sınav problemleri: kazanılan / kaybedilen onarım | 6 / 2 | 2 / 3 | | |

## Yorum

1. **Arenada hafızanın etkisi net.** Açık modda Attacker'ın geçerli saldırı oranı turlar ilerledikçe yükseliyor
   (%52 → %64 → %84 → %84); kapalı modda yerinde sayıyor (%48 → %32 → %52 → %56). Fark istatistiksel olarak anlamlı
   (p≈0.0006). Hafıza ayrıca LLM hatalarını yarıdan fazla azaltıyor (9 vs 22): geri getirilen geçerli mutasyon
   örnekleri modelin düzgün JSON/kod üretmesine yardım ediyor gibi görünüyor [çıkarım].
2. **Defender sınıflandırması hafızayla belirgin iyi** (%91.5 vs %76.6, p≈0.02); tam onarım zaten iki modda da
   yüksek, fark anlamlı değil.
3. **Dış sınavda (görülmemiş 50 problem) yön hafıza lehine ama kanıt zayıf.** Açık mod T0→T100 +6 puan, kapalı mod
   −5 puan. Ancak hiç hafıza yokken bile iki T0 sınavı arasında 2–6 puan, kapalı modun kendi sınavları arasında
   (T0/T50/T100) Attacker için 12 puana varan oynama var. 50 problemlik tek örnekle +10 puanlık onarım farkı
   anlamlı değil (p≈0.26). Genellemeyi iddia etmek için her moddan birkaç tekrar (farklı seed/sıcaklık) gerekir.
4. **Kısıt:** Açık koşu turn 50 sınavı sırasında kesildi (Claude oturumu kapandı) ve `--resume` ile 51. turdan
   devam etti; yarıda kalan sınav tekrar koşulmadığı için açık modda T50 sınavı yok. Arena turları ve hafıza kaybı
   olmadı (50 tur, 44 episode korunmuştu). Karşılaştırma T0 ve T100 üzerinden yapıldı.

Komutlar (ortak: `--turns 100 --exam-interval 50 --attacker-model qwen3.5:9b --defender-model qwen3.5:9b`):
`--memory-mode on --fresh-memory` (sonra `--resume`) ve `--memory-mode off --fresh-memory`.
Ayrıntılı tur/hafıza analizleri: [analysis_memory_on.md](analysis_memory_on.md), [analysis_memory_off.md](analysis_memory_off.md).

---

## Ayrıntılı tablolar (otomatik üretildi)


Only `--memory-mode` differs. Attacker and Defender `qwen3.5:9b` (Ollama, thinking off); arena = 8 MLCQ problems in the same order `(turn-1) % 8` in both runs; external exam = 50 unseen problems + 50 clean controls; referee 1-2 broken tests; strict LLM; test results hidden; `local_graph` backend; fresh memory. Temperature > 0 (attacker 0.7, defender 0.2): each run is ONE sample, so differences of a few points are within run-to-run noise.

Note: exam(s) after turn [50] exist in only one run. The memory-ON run was interrupted during its turn-50 exam (the Claude session hosting the job ended) and continued with `--resume` from turn 51; a resumed run does not redo an interrupted exam. The fair before/after comparison is turn 0 vs turn 100.

Outputs: `outputs_mm_on_100` (ON), `outputs_mm_off_100` (OFF).

## 1. Run summary

| Metric | Memory ON | Memory OFF |
|---|---|---|
| memory_mode (progress.json / scoreboard) | on / on | off / off |
| status / turns | finished / 100 | finished / 100 |
| Memory at end: KG nodes / episodes | 122 / 91 | 0 / 0 |
| Attacker wins | 5 | 5 |
| Defender wins | 66 | 42 |
| Rejected by referee gate | 20 | 31 |
| Attacker LLM failures (no usable output) | 9 | 22 |
| Valid 1-2 broken attack rate (all turns) | 71.0% | 47.0% |
| Defender full repair (defended turns) | 92.96% | 89.36% |
| Defender classification (defended turns) | 91.55% | 76.6% |
| Final ELO attacker / defender | 905.97 / 1352.43 | 957.12 / 1289.38 |

## 2. Self-play by 25-turn window

Valid = the attack broke exactly 1-2 tests. Repair and classification count defended turns only.

| Window | Mode | Valid attacks | LLM failures | Rejected | Attacker wins | Defender full repair | Defender classification |
|---|---|---|---|---|---|---|---|
| T1-25 | ON | 52% (13/25) | 4 | 8 | 3 | 77% (10/13) | 85% (11/13) |
| T1-25 | OFF | 48% (12/25) | 6 | 7 | 0 | 100% (12/12) | 75% (9/12) |
| T26-50 | ON | 64% (16/25) | 2 | 7 | 0 | 100% (16/16) | 81% (13/16) |
| T26-50 | OFF | 32% (8/25) | 8 | 9 | 1 | 88% (7/8) | 88% (7/8) |
| T51-75 | ON | 84% (21/25) | 2 | 2 | 0 | 100% (21/21) | 100% (21/21) |
| T51-75 | OFF | 52% (13/25) | 5 | 7 | 2 | 85% (11/13) | 69% (9/13) |
| T76-100 | ON | 84% (21/25) | 1 | 3 | 2 | 90% (19/21) | 95% (20/21) |
| T76-100 | OFF | 56% (14/25) | 3 | 8 | 2 | 86% (12/14) | 79% (11/14) |

## 3. External exam (50 unseen problems + 50 clean controls)

| Metric | ON T0 | OFF T0 | ON T50 | OFF T50 | ON T100 | OFF T100 | Delta ON T0->T100 | Delta OFF | ON minus OFF |
|---|---|---|---|---|---|---|---|---|---|
| Attacker valid 1-2 broken (%) | 34.0 | 40.0 | - | 50.0 | 46.0 | 38.0 | +12.0 | -2.0 | +14.0 |
| Defender bug detection (%) | 80.0 | 78.0 | - | 80.0 | 80.0 | 74.0 | +0.0 | -4.0 | +4.0 |
| Defender full repair (%) | 70.0 | 70.0 | - | 74.0 | 78.0 | 68.0 | +8.0 | -2.0 | +10.0 |
| Defender avg test pass (%) | 91.6 | 91.2 | - | 93.2 | 94.0 | 90.8 | +2.4 | -0.4 | +2.8 |
| Defender classification (%) | 68.0 | 72.0 | - | 70.0 | 72.0 | 64.0 | +4.0 | -8.0 | +12.0 |
| Defender combined (%) | 69.0 | 71.0 | - | 72.0 | 75.0 | 66.0 | +6.0 | -5.0 | +11.0 |
| Clean controls kept clean (%) | 92.0 | 96.0 | - | 92.0 | 96.0 | 94.0 | +4.0 | -2.0 | +6.0 |
| False positive rate (%) | 8.0 | 4.0 | - | 8.0 | 4.0 | 6.0 | -4.0 | +2.0 | -6.0 |
| Memory KG nodes | 0 | 0 | - | 0 | 122 | 0 | +122.0 | +0.0 | +122.0 |

### Exam problems, repair status T0 -> T100

| Transition | Memory ON | Memory OFF |
|---|---|---|
| gained | 6 | 2 |
| regressed | 2 | 3 |
| always_solved | 33 | 32 |
| still_unsolved | 9 | 13 |

Final exam (T100): repaired only with memory ON: 7 (EXAM-TD-109, EXAM-TD-114, EXAM-TD-124, EXAM-TD-125, EXAM-TD-126, EXAM-TD-138, EXAM-TD-150); only with memory OFF: 2 (EXAM-TD-106, EXAM-TD-120).

