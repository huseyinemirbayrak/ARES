# ARES Deney Raporları (LLM Benchmark Reports)

Bu klasör, yerel Ollama modelleri (`qwen2.5-coder:7b`, `llama3.1:8b`, `qwen3:8b`, `qwen3.5:9b`) üzerinde yürütülen ARES çekişmeli öz-oyun (self-play) deneylerinin GitHub uyumlu raporlarını içerir. Ham loglar, SQLite bellek depoları ve ara JSONL çıktıları `.gitignore` kapsamındaki `outputs/`, `memory_store/` ve `generated_datasets/` dizinlerinde tutulduğundan burada yalnızca özet raporlar yer alır.

## 1. 8 Turluk Başlangıç Serisi (`01_8turn_baseline`)
Varsayılan 8 MLCQ Arena problemi üzerinde 1 tam döngü (`Turn 0 -> Turn 8`).
- [qwen2.5-coder:7b](01_8turn_baseline/report_qwen2_5_coder_7b.md)
- [llama3.1:8b](01_8turn_baseline/report_llama3_1_8b.md)
- [qwen3:8b](01_8turn_baseline/report_qwen3_8b.md)
- [qwen3.5:9b](01_8turn_baseline/report_qwen3_5_9b.md)

## 2. 68 Turluk Tam Veriseti Serisi (`02_full_68turn`)
Tüm ayrık Arena problemleri (8 MLCQ + 40 QuixBugs + 12 Agent-Green + 5 CleanVul + 3 Custom = 68 problem / 340 test) ve `Turn 0 / 34 / 68` ana sınav ölçümleri.
- [4 Model Karşılaştırma Özeti](02_full_68turn/report_full68_comparison.md)
- [qwen2.5-coder:7b](02_full_68turn/report_full68_qwen2_5_coder_7b.md)
- [llama3.1:8b](02_full_68turn/report_full68_llama3_1_8b.md)
- [qwen3:8b](02_full_68turn/report_full68_qwen3_8b.md)
- [qwen3.5:9b](02_full_68turn/report_full68_qwen3_5_9b.md)

## 3. Gece Koşusu — Hakem Kapısı & Temiz Kontrol Genişletmesi (`03_night_20261130`)
68 tur, `num_ctx=6144`, hakem kapısı açık ve temiz kontrol testleriyle yürütülen karşılaştırma serisi.
- [4 Model Gece Koşusu Karşılaştırması](03_night_20261130/report_night_comparison.md)
- [qwen2.5-coder:7b](03_night_20261130/report_night_qwen2_5_coder_7b.md)
- [llama3.1:8b](03_night_20261130/report_night_llama3_1_8b.md)
- [qwen3:8b](03_night_20261130/report_night_qwen3_8b.md)
- [qwen3.5:9b](03_night_20261130/report_night_qwen3_5_9b.md)

## 4. Hafıza Açık vs Kapalı Kontrol Deneyi (`04_memory_mode_100`)
`qwen3.5:9b`, 100 tur, sınav Turn 0 / 50 / 100; tek fark `--memory-mode on|off`.
- [Hafıza Açık vs Kapalı Karşılaştırması](04_memory_mode_100/report_memory_on_vs_off.md)
- [Hafıza açık koşu analizi](04_memory_mode_100/analysis_memory_on.md) · [Hafıza kapalı koşu analizi](04_memory_mode_100/analysis_memory_off.md)

## 5. 4 LLM × 100 Tur + 57 Görülmemiş Sınav (`05_memory_100_allnew`)
Arena = 8 MLCQ (`100 tur`) · Dış Sınav = `all_new` (`57 problem`: Turn 0 & Turn 100) · `strict_llm=True`, `hide_test_results=True`, `--memory-mode on|off` (`qwen3.5:9b` yalnızca `ON`).
- [4 Model Genel Karşılaştırma Özeti](05_memory_100_allnew/report_comparison.md)
- [qwen2.5-coder:7b](05_memory_100_allnew/report_qwen2_5_coder_7b.md) ([bootstrap](05_memory_100_allnew/bootstrap_qwen2_5_coder_7b.md))
- [llama3.1:8b](05_memory_100_allnew/report_llama3_1_8b.md) ([bootstrap](05_memory_100_allnew/bootstrap_llama3_1_8b.md))
- [qwen3:8b](05_memory_100_allnew/report_qwen3_8b.md) ([bootstrap](05_memory_100_allnew/bootstrap_qwen3_8b.md))
- [qwen3.5:9b (ON)](05_memory_100_allnew/report_qwen3_5_9b.md) ([bootstrap](05_memory_100_allnew/bootstrap_qwen3_5_9b.md))
