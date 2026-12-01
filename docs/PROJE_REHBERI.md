# ARES Proje Rehberi — Sınıf Sınıf, Metot Metot

Bu belge ARES'in tüm kendi kodunu (`ares/` altındaki modüller, `configs/`, `run_ares.py`, `tests/`) açıklar.
`ares/datasets/QuixBugs-master`, `agent-green-main` ve `CleanVul-main` klasörleri dışarıdan alınmış
üçüncü taraf projelerdir. ARES onları yalnızca problem kaynağı olarak okur, bu yüzden burada anlatılmıyorlar.

Satır numaraları yaklaşıktır ve belgenin yazıldığı andaki koda göredir.

---

## 1. Büyük resim

ARES iki LLM ajanını birbirine karşı oynatır:

- **Saldırgan (Attacker):** Doğru çalışan bir Python fonksiyonuna, testlerden yalnızca **1 veya 2'sini** bozacak
  küçük, sinsi bir bug yerleştirir.
- **Savunmacı (Defender):** Bu kodu inceler, bug var mı yok mu, varsa hangi türden olduğunu söyler ve kodu onarır.
- **Hakem (Referee):** Kodları gerçekten çalıştırıp testlerle puanlar. LLM kullanmaz, %100 deterministiktir.
- **Hafıza (Memory):** Her turdan çıkan dersleri saklar ve sonraki turlarda ajanların prompt'una ekler.
  "Oynayarak öğrenme" bu hafıza üzerinden olur; model ağırlıkları hiç değişmez.
- **Sınav (Exam):** Arena'da görülmeyen sabit bir problem setiyle, oyundan önce (Turn 0) ve belli aralıklarla
  Defender'ın gelişimi ölçülür.

### Bir turun akışı

```
select_problem_and_memory      sıradaki problemi seç, Saldırganın hafızasını getir
        │
attacker_turn                  Saldırgan bozuk kodu üretir, Hakem testleri çalıştırır
        │
   [Hakem kapısı] ── 0 test bozdu / >2 bozdu / sözdizimi hatası / LLM çıktı vermedi
        │                                   │
        │ 1–2 test bozdu (geçerli)          ▼
        ▼                            referee_rejection   Defender HİÇ çalışmaz
defender_turn                        (ceza + tek taraflı ELO;
   Defender teşhis + onarım           LLM hatasında ceza/ELO/hafıza yok)
        │                                   │
referee_evaluation                          │
   onarılan kodu test et, kazananı,         │
   ödülleri ve ELO'yu hesapla               │
        │                                   │
        └──────────────┬────────────────────┘
                       ▼
generate_reflexion             iki ajan için ders metinlerini üret
                       │
update_memory                  dersleri hafızaya yaz, doğrulanmış bug'ı veri setine kaydet
                       │
        ┌──────────────┼────────────────┐
        ▼              ▼                ▼
periodic_external_exam  sonraki tur     END
```

### Klasör haritası

| Yol | Ne var |
|---|---|
| `run_ares.py` | Giriş noktası; `ares.cli.main()`'i çağırır |
| `ares/cli.py` | Komut satırı: ayarları okur, nesneleri kurar, oyunu başlatır, özet basar |
| `ares/models.py` | Tüm veri modelleri (Pydantic) ve LLM çıktısını temizleyen yardımcılar |
| `ares/agents/` | Saldırgan, Defender, LLM istemcisi, AST mutasyon/onarım motoru, prompt yükleyici |
| `ares/referee/` | Deterministik hakem: güvenli alt süreçte test çalıştırma, puanlama, ELO |
| `ares/memory/` | Hafıza yöneticisi (SQLite + JSON), gerçek Cognee adaptörü, ders üretimi, öğrenme raporu |
| `ares/orchestrator/` | LangGraph ile tur akışını yöneten orkestratör |
| `ares/evaluation/` | Dış sınav ve önce/sonra karşılaştırma raporu |
| `ares/datasets/` | Problem yükleyiciler, tak-çıkar adaptörü, hazır veri setleri, üretilen bug deposu |
| `configs/game_config.yaml` | Oyunun tüm varsayılan ayarları |
| `configs/prompts/*.yaml` | Saldırgan ve Defender'ın 5 bölümlü prompt'ları |
| `tests/` | `pytest` testleri |
| `memory_store/` | Hafıza dosyaları (`ares_episodic_graph.sqlite3`, `cognee_portable_graph.json`) |
| `outputs/` | Koşu çıktıları (tur logu, sınavlar, skor tablosu, raporlar) |
| `generated_datasets/` | Oyun sırasında üretilen, Hakemce doğrulanmış bug'lar |

---

## 2. `ares/models.py` — Veri modelleri

Projedeki her nesnenin şekli burada tanımlıdır. Hepsi Pydantic `BaseModel`'dir: alan tipleri otomatik doğrulanır
ve `.model_dump()` ile sözlüğe çevrilir.

### Sabitler ve yardımcılar

| Ad | Ne yapar |
|---|---|
| `DefectCategory` | İzin verilen 7 bug türü: `off_by_one_boundary` (sınır hatası), `empty_or_singleton_debt` (boş/tek elemanlı girdi), `negative_or_zero_edge_debt` (negatif/sıfır), `precision_or_rounding_debt` (yuvarlama), `tie_breaker_or_duplicate_debt` (eşitlik/sıralama), `state_accumulation_debt` (biriken durum), `clean` (bug yok) |
| `VALID_DEFECT_CATEGORIES` | Aynı listenin küme hâli; hızlı kontrol için |
| `normalize_defect_category(raw, default)` | LLM'in yazdığı serbest metni ("Off-by-one", "rounding error"...) anahtar kelimelerle 7 kategoriden birine eşler |
| `safe_int(val, default)` | LLM'in "line 4" gibi yazdığı değerden sayıyı çeker |
| `safe_bool(val, default)` | "false", "no", "0", "clean" gibi metinleri doğru `bool`'a çevirir |

### Sınıflar

| Sınıf | Ne temsil eder | Önemli alanlar |
|---|---|---|
| `UnitTestCase` | Tek bir test | `test_id`, `call_expr` (ör. `max_subarray_sum([-2,1])`), `expected_output`, `is_edge_case`, `setup_code` (testten önce çalışan, ajanlara gösterilmeyen yardımcı kod) |
| `CandidateMutation` | Önceden hazırlanmış bir bug önerisi | `mutation_id`, `defect_type`, `strategy_name`, `mutated_code`, `expected_broken_count` |
| `CodeProblem` | Bir problem | `problem_id`, `title`, `function_name`, `description`, `clean_code` (doğru kod), `test_cases`, `candidate_mutations` |
| `StructuredPromptConfig` | 5 bölümlü prompt | `task`, `recipe`, `output`, `validation`, `examples` |
| `AttackerOutput` | Saldırganın cevabı | `mutated_code`, `injected_defect_type`, `attack_strategy`, `explanation`, `used_llm`, `llm_no_output` (LLM hiç kullanılabilir çıktı vermediyse `True`) |
| `DefenderOutput` | Defender'ın cevabı | `is_defective`, `predicted_defect_type`, `defect_location_line`, `diagnosis`, `defense_strategy`, `repaired_code`, `used_llm`, `skipped` (Hakem kapısında atlandıysa `True`) |
| `SingleTestExecution` | Tek testin sonucu | `passed`, `actual_output`, `error_message` |
| `SuiteExecutionResult` | Bir kodun tüm testlerdeki sonucu | `syntax_valid`, `timed_out`, `total_tests`, `passed_count`, `failed_count`, `failed_test_ids`, `test_details` |
| `RefereeVerdict` | Hakemin tur kararı | `attack_validity` (geçerli / no-op / çok bozmuş / sözdizimi), `ground_truth_defect`, `classification_correct`, `defense_repaired_all_tests`, `winner` (`attacker`/`defender`/`draw`/`rejected`), `attacker_reward`, `defender_reward`, `defender_skipped`, `attacker_llm_failed` |
| `TurnRecord` | Bir turun tam kaydı | çıktılar + karar + tur sonrası ELO + hafıza kimlikleri. `self_play_turns.jsonl`'deki her satır budur |
| `ExamResult` | Bir sınavın sonucu | onarım/tespit/sınıflandırma oranları, problem bazlı detaylar, temiz kontrol metrikleri (`defender_clean_control_pass_rate`, `defender_false_positive_rate`) |
| `TurnReflexion` | Turdan çıkan dersler | `attack_diff`, `repair_diff`, `attacker_lesson`, `defender_lesson`, `attacker_outcome`, `defender_outcome` |
| `ARESGraphState` | LangGraph'ın düğümler arasında taşıdığı durum | `turn_id`, `current_problem`, çıktılar, `verdict`, ELO'lar, sayaçlar (`attacker_wins`, `rejected_attacks`, `attacker_llm_failures`...) |

#### `StructuredPromptConfig.render_system_prompt(memories, blind_mode, hide_test_results)`
Sistem prompt'unu birleştirir. Sırası:
1. `[1. TASK]` — görev tanımı.
2. Görünürlük talimatı — kör mod / test sonuçları gizli modu varsa buraya eklenir.
3. `[2. RECIPE]`, `[3. OUTPUT SCHEMA]`, `[4. VALIDATION CHECKLIST]`, `[5. EXAMPLES]`.
4. `[RETRIEVED EPISODIC & DIFF MEMORY]` — hafızadan gelen dersler madde madde. **Hafıza prompt'a burada girer.**

---

## 3. `ares/agents/` — Ajanlar

### 3.1 `prompt_loader.py`

| Ad | Ne yapar |
|---|---|
| `DEFAULT_ATTACKER_PROMPT_PATH`, `DEFAULT_DEFENDER_PROMPT_PATH` | `configs/prompts/` altındaki YAML dosyalarının yolu |
| `REQUIRED_SECTIONS` | Zorunlu 5 bölüm: `task`, `recipe`, `output`, `validation`, `examples` |
| `load_prompt_config(path)` | YAML'ı okur, 5 bölümün hepsi var mı kontrol eder, `StructuredPromptConfig` döndürür |

### 3.2 `llm_client.py` — LLM ile konuşan katman

| Ad | Ne yapar |
|---|---|
| `_is_embedding_model(name)` | Model adı "embed", "nomic", "bge-" gibi içeriyorsa onu sohbet modeli saymaz |
| `extract_json_object(raw_text)` | LLM cevabından JSON'u güvenle çıkarır: `<think>` bloklarını siler, önce tüm metni, sonra ```` ``` ```` bloklarını, en son metindeki her `{` konumunu dener; `mutated_code`/`repaired_code` içereni tercih eder |
| `infer_llm_provider(llm_mode, base_url, api_key)` | Adresin Ollama mı yoksa OpenAI uyumlu (LM Studio, vLLM) bir sunucu mu olduğunu tahmin eder (port, `/v1`, `https`, API anahtarı) |

**`class LocalLLMClient`**

| Metot | Ne yapar |
|---|---|
| `__init__(provider, model_name, base_url, temperature, mode, timeout_seconds, api_key, num_ctx)` | Bağlantı ayarlarını saklar. `num_ctx` en az 2048 olur |
| `_openai_url(suffix)` | `/v1`'i iki kez eklemeden OpenAI uyumlu adres kurar |
| `_auth_headers()` | API anahtarı varsa `Authorization` başlığı |
| `is_live_llm_available()` | Sunucuya **bir kez** sorar (sonucu saklar). Ollama'da model listesini alır; istenen model yoksa `:latest` eşleşmesini, o da yoksa ilk sohbet modelini seçip uyarı basar. `adaptive_local` modunda her zaman `False` |
| `generate_json(system_prompt, user_prompt)` | Asıl LLM çağrısı. Ollama'da `/api/chat`'e `format: json`, `temperature`, `num_ctx` ve cevap sınırı `num_predict` (768–1792 token) gönderir. `qwen3` ile başlayan modellerde düşünme modunu kapatır (`think: False`). 5xx hatalarında ve bağlantı kopmalarında 3 kez dener. Hata olursa `last_error`'a yazıp `None` döner |

### 3.3 `ast_mutator.py` — Kural tabanlı bug üretici ve onarıcı

LLM olmadan (çevrimdışı modda) veya veri setinde hazır bug yoksa kullanılır.

**`class ASTSurgicalMutator`** — doğru koddan bug önerileri üretir

| Metot | Ne yapar |
|---|---|
| `ComparatorSwaps` | `<=`↔`<`, `>=`↔`>` dönüşüm tablosu |
| `_resolve_scope(tree, function_name)` | Kod ağacında hedef fonksiyonu bulur |
| `generate_candidates(clean_code, function_name)` | Kodu ayrıştırır ve aşağıdaki 6 kuralı uygular. Hedef fonksiyonda uygun yer yoksa tüm modülde dener |
| `_generate_for_scope(...)` | Kuralların uygulandığı yer: **1)** `if not x:` → `if len(x) <= 1:` (tek eleman hatası), **2)** `acc = seq[0]` → `acc = max(0, seq[0])` (negatif hatası), **3)** karşılaştırma operatörü kaydırma (sınır hatası), **4)** `round(x, 2)` → `round(x, 1)`, **5)** sıralama anahtarını ters çevirme (eşitlik hatası), **6)** `+ 1` / `- 1` kaldırma (indeks hatası) |

**`class ASTSurgicalRepairer`**

| Metot | Ne yapar |
|---|---|
| `generate_candidate_repairs(mutated_code, predicted_defect, allow_advanced_rules)` | Değişken adından bağımsız regex/AST kalıplarıyla onarım önerileri üretir: `max(0, ...)` kaldırma, `x = 0` → `x = seq[0]`, karşılaştırma operatörü düzeltme ve gelişmiş kurallar (`len(x) <= 1` → `not x`, `return -1` → `return 0` gibi) |

### 3.4 `attacker.py` — Saldırgan

**`class AttackerAgent`**

| Metot | Ne yapar |
|---|---|
| `__init__(prompt_path, llm_client, blind_mode, strict_llm, max_static_retries, hide_test_results)` | Prompt'u yükler. Varsayılan sıcaklık 0.7, yani yaratıcı. Kendi küçük test kontrolü için bir Hakem kopyası tutar |
| `build_prompts(problem, memories)` | Sistem prompt'u (hafıza dahil) ve kullanıcı prompt'u: problem kimliği, AST özellikleri, açıklama, **doğru kod**, testlerin listesi (kör modda gizli) ve "yalnızca 1–2 test bozulsun" talimatı |
| `attack(problem, memory, turn_id, memories)` | Ana metot. LLM'e sorar; cevap geçersizse hatayı yazıp bir kez daha dener (`max_static_retries`). Geçerliyse `AttackerOutput` döner. Hepsi başarısız olursa: katı modda (`strict_llm`) doğru kodu geri döndürür (`llm_no_output` = LLM hiç çıktı vermedi mi); katı mod kapalıysa kural tabanlı saldırıya geçer. LLM'e ulaşılamıyorsa ve katı mod açıksa hata fırlatır |
| `_validate_llm_attack_reason(payload, problem)` | LLM çıktısını **test çalıştırmadan** kontrol eder: kod boş mu, sözdizimi doğru mu, fonksiyon adı duruyor mu, doğru kodun aynısı mı (yalnızca yorum/boşluk değişikliği) |
| `_validate_llm_attack(...)` | Yukarıdakinin yalnızca evet/hayır döndüren hâli |
| `_ensure_candidates(problem)` | Problemin hazır bug önerileri yoksa `ASTSurgicalMutator` ile üretir. Test sonuçları gizli değilse en az 1 test bozanları seçer |
| `_adaptive_attack(problem, memory, turn_id)` | Çevrimdışı saldırı: öneriler arasından hafızadaki istatistiklere göre seçer (denenmemiş olan +2, daha önce kazanan bonus, yakalanan ceza, çok bozmuş olan −10) |

### 3.5 `defender.py` — Savunmacı

**`class DefenderAgent`**

| Metot | Ne yapar |
|---|---|
| `__init__(...)` | Saldırganla aynı ayarlar. Varsayılan sıcaklık 0.2, yani daha tutarlı |
| `build_prompts(problem, mutated_code, attacker_suite, memories)` | Üç mod var. **Kör:** testler gizli. **Test sonuçları gizli (varsayılan):** testlerin tanımı görünür, sonuçları görünmez; "kodu testlere karşı kafanda çalıştır, bug yoksa `clean` de" talimatı. **Açık:** hangi testlerin kaldığı ve hata mesajları da verilir |
| `defend(problem, mutated_code, attacker_suite, memory, turn_id, memories)` | Ana metot. Hafızayı getirir (verilmediyse), LLM'e sorar, çıktıyı doğrular, gerekirse bir kez düzeltme ister. Geçerli cevaptan `DefenderOutput` kurar. LLM başarısız olursa katı modda kodu değiştirmeden döndürür; değilse kural tabanlı savunmaya geçer |
| `_validate_llm_defense_reason(payload, problem, mutated_code, attacker_suite)` | Kod boş mu, sözdizimi doğru mu, fonksiyon duruyor mu? Test sonuçları gizliyken tek ek kural: "bug var" deyip kodu hiç değiştirmemek çelişkidir, reddedilir |
| `_validate_llm_defense(...)` | Evet/hayır hâli |
| `_diagnose_defect(mutated_code, attacker_suite)` | Çevrimdışı teşhis: satır satır regex kalıplarıyla bug türü ve satırı tahmin eder |
| `_apply_generalizable_repair(problem, mutated_code, predicted_defect, memory)` | Çevrimdışı onarım: önce hafızada bu fonksiyon için doğrulanmış onarım var mı bakar, sonra `ASTSurgicalRepairer` önerilerini dener. Test sonuçları gizliyse testleri çalıştırıp en iyisini **seçmez**; bu kopya çekmek olurdu |
| `_adaptive_defend(...)` | Teşhis ile onarımı birleştirir |

---

## 4. `ares/referee/deterministic_referee.py` — Hakem

LLM kullanmaz. Kodları gerçekten çalıştırır.

### Güvenlik ve yardımcılar

| Ad | Ne yapar |
|---|---|
| `_SAFE_SUBPROCESS_ENV_KEYS`, `_safe_subprocess_env()` | Test edilen kod, API anahtarları gibi sırları görmesin diye alt sürece yalnızca `PATH`, `TEMP` gibi zararsız ortam değişkenleri verilir |
| `_normalize_value(val)` | Karşılaştırma öncesi değerleri eşitler: tuple/küme/generator → liste, ondalıklar 6 haneye yuvarlanır |
| `_ast_equal(a, b)` | İki kodun söz dizimi ağacı aynı mı (yorum ve boşluk farkı yok sayılır) |
| `_strict_equal(a, b)` | `True` ile `1` eşit sayılmaz |
| `_BLOCKED_MODULES`, `_BLOCKED_CALLS`, `_check_code_safety(tree)` | `os`, `sys`, `subprocess`, `socket` importlarını ve `open`, `eval`, `exec`, `getattr`, `__import__` gibi çağrıları içeren kodu çalıştırmadan reddeder |
| `_SUBPROCESS_RUNNER`, `_SUBPROCESS_BATCH_RUNNER` | Alt süreçte çalışan küçük Python betikleri |
| `_run_suite_batch_isolated(...)` | Tüm testleri tek alt süreçte çalıştırır (Windows'ta ~5 kat hızlı) |
| `_run_single_test_isolated(...)`, `_run_single_test_in_ns(...)` | Toplu çalıştırma takılırsa her testi ayrı alt süreçte, zaman aşımıyla çalıştırır |
| `_DEFAULT_REWARDS` | Ödül tablosu (aşağıda) |

### `class DeterministicReferee`

| Metot | Ne yapar |
|---|---|
| `__init__(min_broken_tests=1, max_broken_tests=2, timeout_seconds=3, elo_k_factor=32, rewards)` | Kurallar ve ödüller |
| `execute_test_suite(code, test_cases)` | Kodu ayrıştırır, güvenlik kontrolü yapar, testleri alt süreçte çalıştırır, `SuiteExecutionResult` döner |
| `verify_bug_mutation(clean_code, mutated_code, test_cases)` | "Bu gerçek, sinsi bir bug mı?" Sözdizimi doğru, güvenli, doğru koddan gerçekten farklı, zaman aşımı yok ve 1–2 test kırıyor olmalı. Sınavda ve bug veri setinde kullanılır |
| `classify_attack_validity(attacker_suite)` | 1–2 test kuralı: `invalid_syntax_or_timeout`, `invalid_no_op_attack` (0 test), `invalid_over_broken_attack` (>2 ya da hepsi) veya `valid_subtle_attack` |
| `evaluate_rejected_attack(turn_id, problem, attacker_output, attacker_suite, attacker_llm_failed)` | **Hakem kapısının kararı.** Defender'ı çalıştırmadan karar üretir: Saldırgana ceza, Defender'a 0 ödül, `winner="rejected"`, `defender_skipped=True`. LLM çıktı vermediyse Saldırgana da ceza yok (`attacker_llm_failed=True`) |
| `evaluate_turn(turn_id, problem, attacker_output, defender_output, attacker_suite)` | Geçerli saldırı turunu puanlar: onarılan kodu çalıştırır, sınıflandırma doğru mu bakar, kazananı ve ödülleri belirler, açıklayıcı geri bildirim metinleri yazar |
| `update_elo(attacker_elo, defender_elo, winner)` | Standart ELO: beklenen skor `1 / (1 + 10^((rakip − kendi) / 400))`, değişim `K × (gerçek − beklenen)` |
| `penalize_rejected_attack_elo(attacker_elo, defender_elo)` | Reddedilen saldırıda yalnızca Saldırgan kaybetmiş sayılır; Defender'ın puanı değişmez |

### Ödül tablosu (varsayılan)

| Durum | Saldırgan | Defender |
|---|---:|---:|
| Geçerli saldırı, Defender onaramadı | +1.0 | −0.8 (sınıflandırma doğruysa −0.3) |
| Geçerli saldırı, Defender tam onardı ve doğru sınıflandırdı | +0.25 | +1.0 |
| Geçerli saldırı, Defender tam onardı, sınıflandırma yanlış | +0.25 | +0.75 |
| 0 test bozdu (reddedildi) | −0.8 | 0 (oynamadı) |
| >2 test bozdu (reddedildi) | −0.9 | 0 (oynamadı) |
| Sözdizimi hatası/zaman aşımı (reddedildi) | −1.0 | 0 (oynamadı) |
| LLM hiç çıktı vermedi | 0 | 0 |

---

## 5. `ares/memory/` — Hafıza

### 5.1 `reflexion.py` — Ders üretimi

| Fonksiyon | Ne yapar |
|---|---|
| `extract_ast_features(code)` | Kodun yapısal etiketlerini çıkarır: `for_loop`, `while_loop`, `boundary_comparison`, `empty_or_len_guard`, `sorting_or_heap`, `float_or_rounding`, `recursion`, `string_or_regex` gibi. Hafızada "bu koda benzeyen geçmiş dersler" aranırken kullanılır |
| `compute_compact_diff(before, after, max_lines=14)` | İki kod arasındaki farkı en fazla 14 satırlık kısa bir diff olarak verir |
| `build_turn_reflexion(...)` | Turdan iki ders metni üretir. **Saldırgan:** `[WINNING SUBTLE ATTACK]`, `[CAUGHT SUBTLE ATTACK]`, `[FAILED ATTACK — NO-OP / OVER-BROKEN / SYNTAX]`, her biri diff ve tavsiye içerir. **Defender:** `[VERIFIED REPAIR PATTERN]` (onarım diff'i ve kural) veya `[FAILED REPAIR REFLEXION]` (başarısız diff ve nereye bakması gerektiği). Doğru kodu (`clean_code`) Defender dersine **asla** koymaz; test sonuçları gizliyse test kimliklerini de koymaz. Defender'ın atlandığı turda Defender dersi boştur |

### 5.2 `cognee_memory.py` — Hafıza yöneticisi

| Ad | Ne yapar |
|---|---|
| `_tokenize(text)` | Metni kelime ve operatör kümesine çevirir |
| `_jaccard(a, b)` | İki kümenin benzerliği (kesişim / birleşim) |

**`class CogneeMemoryManager`** (diğer adı `ARESMemoryManager`)

Bellekte şu yapıları tutar: `episodes` (her tur bir kayıt), `nodes`/`edges` (bilgi grafiği), `attacker_strategy_stats`,
`defender_repair_knowledge` (bug türüne göre), `attacker_in_context`/`defender_in_context` (son dersler, en fazla 6).
Bunlar diskte iki yerde tutulur: `ares_episodic_graph.sqlite3` ve `cognee_portable_graph.json`.

| Metot | Ne yapar |
|---|---|
| `__init__(store_dir, backend, top_k_memories=4, auto_export, ...)` | Arka ucu seçer. `cognee`: gerçek Cognee, hazır değilse hata. `local_graph`: yalnızca SQLite+JSON. `auto`: Cognee hazırsa onu, değilse `local_graph`. Klasörde hafıza dosyası varsa yükler |
| `_init_sqlite()` | `kg_nodes`, `kg_edges`, `episodes` tablolarını oluşturur |
| `_stage_node(...)`, `_stage_edge(...)` | Grafiğe düğüm/bağlantı ekler veya günceller (hem bellekte hem SQLite'ta) |
| `record_turn_memory(turn_id, problem, attacker_output, defender_output, verdict, reflexion, ...)` | **Turu hafızaya yazar:** **1)** Saldırgan strateji istatistikleri (kullanım, kazanma, yakalanma, çok bozma). **2)** Defender bilgisi (bug türüne göre karşılaşma, başarılı onarım, doğrulanmış diff'ler); Defender atlandıysa hiç dokunulmaz. **3)** Kayıt (episode). **4)** Grafik düğüm ve bağlantıları. **5)** Son ders listeleri. **6)** Cognee açıksa dersleri Cognee'ye gönderir. **7)** `auto_export` açıksa JSON dosyasını baştan yazar |
| `close()` | Cognee'nin arka plan işini kapatır |
| `flush_cognee()` | Biriken Cognee derslerini tek seferde işler (`cognify`) |
| `_sync_sqlite_from_memory()` | Bellekteki her şeyi SQLite'a tek işlemde yazar |
| `retrieve_attacker_memories(problem, top_k)` | Saldırgan için ders seçer. Puan: %65 AST benzerliği + %35 kelime benzerliği; geçerli ve kazanan saldırıya +0.25, geçerli ama yakalanana +0.15, aynı probleme +0.20. En iyi `k` dersin içinde en fazla **1** başarısız saldırı dersi olur. Sona son 2 ders eklenir. En fazla `k+2` ders döner |
| `retrieve_defender_memories(problem, mutated_code, failed_test_ids, top_k)` | Defender için ders seçer. **Yalnızca** Defender'ın geçerli bir saldırıya karşı gerçekten oynadığı turlar kullanılır. Puan: AST ve kelime benzerliği; doğrulanmış onarıma +0.25. Sona filtrelenmiş son 2 ders eklenir |
| `_is_valid_defender_episode(ep)` | Bu kayıt Defender dersi olarak kullanılabilir mi? |
| `_filter_defender_in_context(lessons)` | Son ders listesinden geçersiz turlara ait ve eski "temiz kod" derslerini atar |
| `get_experience_level()` | Toplam kayıt / karşılaşma sayısı |
| `has_defender_learned_defect(defect_type)` | Defender bu bug türüyle hiç karşılaştı mı? |
| `_build_bundle_dict(role)` | Dışa aktarılacak sözlüğü kurar; `role` ile yalnızca Saldırgan veya yalnızca Defender hafızası seçilebilir |
| `export_portable_bundle(target_path, role)` | Hafızayı `.json` ya da `.zip` olarak dışa verir (zip'e Cognee klasörleri de girer) |
| `import_portable_bundle(source_path, mode)` | Dışarıdan hafıza yükler. `replace`: tamamen değiştirir. `merge`: birleştirir. Zip içinden klasör dışına dosya yazdırma girişimlerini (zip-slip) engeller, eski şemaları dönüştürür, eksik `attack_validity` alanını `"unknown"` yapar, eski "temiz" derslerini ayıklar ve SQLite'ı eşitler |
| `inspect_bundle(source_path)` | Bir hafıza dosyasının özetini döndürür (`--inspect-memory`) |

### 5.3 `cognee_engine.py` — Gerçek Cognee SDK adaptörü

Cognee, metinleri anlam vektörüne çevirip bir bilgi grafiği kuran harici bir kütüphanedir. Kurulu değilse ve
`backend=auto` ise hiç kullanılmaz. 68 turluk koşular `local_graph` ile yapıldı.

**`class RealCogneeEngine`**

| Metot | Ne yapar |
|---|---|
| `ATTACKER_DATASET`, `DEFENDER_DATASET` | Cognee'deki iki ayrı veri seti adı |
| `__init__(store_dir, llm_provider, llm_model, ..., embedding_model, search_type)` | Ayarları saklar; Cognee'nin dosyalarını `store_dir/cognee_system` ve `cognee_data` altında tutar |
| `is_package_installed()` | `cognee` paketi kurulu mu? |
| `_openai_models_url()` | `/v1/models` adresi |
| `check_readiness()` | Paket kurulu mu, LLM ve embedding modeli erişilebilir mi? |
| `_ensure_loop()`, `_run_async(coro)` | Cognee asenkron çalışır; bunun için arka planda kalıcı bir olay döngüsü kurar |
| `close()` | O döngüyü durdurur |
| `_ensure_configured()` | Cognee'yi içe aktarmadan önce ortam değişkenlerini ayarlar (telemetri kapalı, LLM/embedding adresleri) |
| `add_lessons(items)` | Dersleri Cognee'ye ekler (`cognee.add`) |
| `cognify_datasets(datasets)` | Eklenenleri grafiğe işler (`cognee.cognify`) |
| `ingest_lesson(dataset, text)` | Ekle ve işle, tek adımda |
| `search_lessons(dataset, query, top_k)` | Anlamca benzer dersleri arar (`cognee.search`) |
| `_extract_result_text(item)` | Farklı Cognee sürümlerinin sonuç nesnelerinden düz metni çıkarır |
| `prune()` | Cognee verisini sıfırlar |

### 5.4 `learning_report.py` — Hafıza öğrenme raporu

| Ad | Ne yapar |
|---|---|
| `REPORT_SCHEMA` | Rapor sürüm etiketi |
| `CHARS_PER_TOKEN_ESTIMATE` | Token tahmini için 3,2 karakter = 1 token (temkinli) |
| `_attacker_outcome(ep)` | Kaydı "kazandı / yakalandı / no-op / çok bozdu / sözdizimi" diye etiketler |
| `_defender_exclusion_reason(ep)` | Bu kayıt Defender'a neden gitmiyor (gidiyorsa `None`) |
| `_episode_ref(ep)`, `_file_size_kb(path)`, `_default_mutated_code(problem)` | Küçük yardımcılar |
| `build_memory_learning_report(memory, preview_problems, attacker, defender, num_ctx, ...)` | Raporun tamamını kurar: toplamlar, Saldırganın öğrendikleri (kazanan/yakalanan diff'ler, en iyi stratejiler), Defender'ın öğrendikleri (doğrulanmış/başarısız onarımlar, bug türüne göre bilgi), dışlananlar, her sınav sorusunda ajanların göreceği dersler ve prompt boyutu, sağlık uyarıları (bağlam penceresi riski, az geçerli saldırı) |

---

## 6. `ares/orchestrator/langgraph_engine.py` — Orkestratör

Tur akışını LangGraph ile çizer. `MemorySaver` her adımdan sonra durumu kaydeder.

**`class ARESLangGraphOrchestrator`**

| Metot | Ne yapar |
|---|---|
| `__init__(problems, exam_problems, attacker, defender, referee, memory, output_dir, on_turn_complete, on_exam_complete, thread_id, initial_elo, bug_collector)` | Parçaları birleştirir, sınav değerlendiricisini kurar, grafiği derler. `on_turn_complete` / `on_exam_complete` ile CLI her turda ekrana yazar |
| `_build_langgraph()` | Düğümleri ve okları tanımlar (bkz. bölüm 1'deki akış). Saldırgandan sonra **koşullu ok** vardır: `_route_after_attack` |
| `_node_select_problem_and_memory(state)` | Tur numarasını artırır, problemi sırayla seçer (`(tur−1) % problem_sayısı`), Saldırganın hafızasını getirir |
| `_node_attacker_turn(state)` | Saldırganı çalıştırır, bozuk kodu Hakemle test eder |
| `_route_after_attack(state)` | **Hakem kapısı:** 1–2 test bozduysa `defend`, değilse `reject` |
| `_node_referee_rejection(state)` | Reddedilen tur: Hakem kararı, boş bir Defender çıktısı, ELO cezası ve sayaç. LLM hatasıysa ELO değişmez ve `attacker_llm_failures` artar |
| `_node_defender_turn(state)` | Defender'ın hafızasını getirir ve Defender'ı çalıştırır |
| `_node_referee_evaluation(state)` | `evaluate_turn`, ELO güncellemesi, kazanma sayaçları |
| `_node_generate_reflexion(state)` | `build_turn_reflexion` ile dersleri üretir |
| `_node_update_memory(state)` | Hafızaya yazar, doğrulanmış bug'ı veri setine kaydeder, `TurnRecord` oluşturur. LLM hatası turunda hafızaya ve veri setine hiçbir şey yazmaz |
| `_node_periodic_external_exam(state)` | Sınavı çalıştırır |
| `_route_after_memory_update(state)` | Sınav zamanı mı (`tur % exam_interval == 0` ya da son tur), sonraki tur mu, bitiş mi? |
| `_route_after_exam(state)` | Sınavdan sonra devam mı, bitiş mi? |
| `get_graph_checkpoint_state()` | Son kaydedilen grafik durumunu verir |
| `run_self_play(num_turns, exam_interval, run_baseline_exam)` | Her şeyi başlatır: önce Turn 0 sınavı, sonra grafiği `num_turns` tur çalıştırır, sonunda çıktıları yazar |
| `_atomic_write_text(path, text)` | Dosyayı önce geçici adla yazıp sonra yerine koyar; yarım dosya kalmaz |
| `_persist_outputs(final_state)` | Çıktıları yazar: `self_play_turns.jsonl`, `external_exams.json`, `pre_post_comparison.json/.md`, `memory_learning_report.json`, `scoreboard_summary.json`. Defender oranları yalnızca Defender'ın oynadığı turlardan hesaplanır, hiç oynamadıysa `null` olur |

---

## 7. `ares/evaluation/exam_evaluator.py` — Dış sınav

**`class ExternalExamEvaluator`**

| Metot | Ne yapar |
|---|---|
| `__init__(exam_problems, referee, include_clean_controls=True)` | Sınav soruları ve temiz kontrol açık mı |
| `run_exam(after_turn, attacker, defender, memory, attacker_elo, defender_elo)` | Her soru için: **A)** Saldırgan yeni bir bug üretmeye çalışır (1–2 test kuralına uyuyor mu?). **B)** Defender'a sabit, önceden doğrulanmış bozuk kod (`canonical_mutation`) verilir; onarım, tespit ve sınıflandırma ölçülür. **C)** Temiz kontrol: Defender'a değiştirilmemiş doğru kod verilir; "bug yok" deyip kodu doğru bırakmalıdır. Sınav sırasında hafızaya **hiçbir şey yazılmaz** |

| Fonksiyon | Ne yapar |
|---|---|
| `build_pre_post_comparison(baseline, final)` | İki sınavı karşılaştırır: metrik farkları ve problem bazlı geçişler (`GAINED`, `REGRESSED`, `ALWAYS_SOLVED`, `STILL_UNSOLVED`) |
| `render_pre_post_markdown(comparison)` | Bunu okunabilir bir Markdown tabloya çevirir |

---

## 8. `ares/datasets/` — Veri setleri

| Dosya / Ad | Ne yapar |
|---|---|
| `mlcq_technical_debt_suite.json` | Varsayılan Arena seti (8 problem) |
| `external_exam_benchmark_50.json` | Varsayılan sınav seti (50 problem: ilk 6'sı eski set, 44'ü arena ile çakışmayan yeni sorular; `scripts/build_exam_50.py` ile üretilir) |
| `external_exam_benchmark.json` | Eski 6 soruluk sınav (testler ve `--append-to-exam-benchmark` için duruyor) |
| `loader.py` → `load_problems(path, exam)` | Yol verilmezse varsayılan Arena ya da sınav setini yükler; işi adaptöre devreder |

### `adapter.py` — Tak-çıkar adaptör

| Ad | Ne yapar |
|---|---|
| `_extract_function_name(clean_code)` | Koddaki ilk fonksiyonun adını bulur |
| `_parse_assert_line(line, fn_name, idx)` | `assert f(x) == y` satırını `UnitTestCase`'e çevirir |
| `_normalize_test_cases(raw_tests, clean_code, fn_name)` | Farklı test yazım biçimlerini (assert metni, sözlük, liste) tek biçime getirir |
| `_auto_populate_mutations(...)` | Problemde hazır bug yoksa AST motoruyla üretir ve gerçekten 1–2 test kıranları seçer |
| `PlugAndPlayDatasetAdapter.load_any_dataset(path)` | `.json`, `.jsonl`, `.yaml`, `.csv` dosyalarını ve `quixbugs`, `agent_green`, `cleanvul`, `all_new` gibi hazır takma adları yükler |
| `PlugAndPlayDatasetAdapter.validate_dataset_report(path)` | Hazırlık raporu: doğru kod tüm testleri geçiyor mu, kaç geçerli bug önerisi var (`--validate-dataset`) |

### `external_suites.py` — Harici setleri ARES formatına çevirme

| Ad | Ne yapar |
|---|---|
| `_make_tests(fn_name, pairs, setup_code)` | (çağrı, beklenen) çiftlerinden 5 test üretir |
| `_strip_trailing_doc_blocks(code)` | QuixBugs dosyalarının sonundaki açıklama bloklarını temizler |
| `_extract_functions_from_file(path, names, preamble)` | Bir dosyadan istenen fonksiyonları ayıklar |
| `load_quixbugs_suite()` | 40 QuixBugs fonksiyonu, her biri 5 testle |
| `load_agent_green_suite()` | 12 Agent-Green fonksiyonu |
| `load_cleanvul_suite()` | 5 CleanVul fonksiyonu |
| `load_all_external_suites()` | Hepsi (57 fonksiyon) |

### `bug_collector.py` — Üretilen bug deposu

| Ad | Ne yapar |
|---|---|
| `_code_ast_fingerprint(...)`, `_mutation_record_fingerprint(...)` | Yorum ve boşluktan bağımsız parmak izi; aynı bug iki kez kaydedilmez |
| `_atomic_write_text(path, text)` | Güvenli dosya yazma |

**`class GeneratedBugDatasetStore`**

| Metot | Ne yapar |
|---|---|
| `__init__(output_dir)` | `generated_datasets/` klasörünü hazırlar, eski kayıtları yükler |
| `_load_existing()` | Önceki koşuların bug'larını yükler; koşular birikir |
| `_allocate_sample_id()` | `GEN-0001` gibi kimlik verir |
| `_bump_rejection(reason)` | Reddedilme nedenini sayar |
| `record_turn_bug(...)` | Turdaki bozuk kod gerçek bir 1–2 test kıran bug mı (Hakem doğrulaması), daha önce kaydedildi mi? Uygunsa `generated_bugs.jsonl`'e ekler; Defender'ı yenip yenmediğini (`evaded_defender`) de not eder |
| `build_exam_benchmark_entries()` | Kayıtlı bug'ları sınav formatına (`CodeProblem`) çevirir |
| `get_summary()` | İstatistikler |
| `_write_benchmark_and_manifest()` | `generated_exam_benchmark.json` ve `dataset_manifest.json` dosyalarını yazar |
| `flush()` | Hiç bug yoksa bile dosyaların var olmasını sağlar |
| `_problem_signature(item)` | Aynı problemi tanımak için imza |
| `append_to_exam_benchmark(target_path)` | Üretilen bug'ları istenen bir sınav dosyasına ekler (`--append-to-exam-benchmark`) |

---

## 9. `ares/cli.py` ve `run_ares.py` — Komut satırı

`run_ares.py` yalnızca `ares.cli.main()`'i çağırır.

| Fonksiyon | Ne yapar |
|---|---|
| `load_game_config(path)` | `configs/game_config.yaml`'ı okur |
| `_configure_logging(verbose)` | Uyarıların ekranda görünmesini sağlar |
| `_resolve_embedding_dimensions(...)` | Embedding boyutunu seçer: CLI > bilinen model > YAML |
| `build_parser(cfg)` | Tüm komut satırı seçeneklerini tanımlar; varsayılanlar YAML'dan gelir |
| `_handle_validate_dataset(path)` | `--validate-dataset` |
| `_handle_inspect_memory(path)` | `--inspect-memory` |
| `_handle_memory_report(source, out, num_ctx)` | `--memory-report`: hafızanın **kopyası** üzerinde öğrenme raporu üretir; kaynak dosyalara dokunmaz |
| `_fmt_pct(value)` | `None` değerini "n/a" yazar |
| `_resolve_dataset_arg(cli, yaml)` | Veri seti yolu ya da takma adı: CLI önceliklidir |
| `_resolve_strict_llm_mode(...)` | `adaptive_local` ile `--strict-llm` çakışmasını çözer |
| `main(argv)` | Sırasıyla: ayarları oku → tek seferlik komutları (`--validate-dataset`, `--inspect-memory`, `--memory-report`) çalıştır → hafızayı kur (`--fresh-memory` ise temizle) → içe/dışa aktarma işlemleri → LLM istemcileri, ajanlar, Hakem → problemleri yükle (Arena ile sınav çakışıyorsa uyar) → orkestratörü çalıştır → tur tablosu ve özet paneli bas |

### Sık kullanılan seçenekler

| Seçenek | Anlamı |
|---|---|
| `--turns N`, `--exam-interval N` | Kaç tur oynanacak, kaç turda bir sınav yapılacak |
| `--dataset`, `--exam-dataset` | Arena ve sınav veri seti (dosya ya da `quixbugs` gibi takma ad) |
| `--attacker-model`, `--defender-model`, `--base-url`, `--llm-mode`, `--api-key`, `--llm-timeout` | LLM ayarları |
| `--num-ctx` | Bağlam penceresi (token). Varsayılan 8192 |
| `--strict-llm` / `--no-strict-llm` | LLM yoksa hata ver / kural tabanlı moda geç |
| `--hide-test-results`, `--blind-attacker`, `--blind-defender` | Ajanların neyi göreceği |
| `--memory-backend`, `--memory-dir`, `--fresh-memory` | Hafıza ayarları |
| `--import-memory`, `--import-mode`, `--export-memory`, `--export-role`, `--import-only`, `--export-only` | Hafıza taşıma |
| `--inspect-memory`, `--memory-report`, `--memory-report-out` | Hafızayı inceleme |
| `--embedding-provider`, `--embedding-model`, `--embedding-dimensions`, `--cognee-search-type`, `--cognify-interval` | Cognee ayarları |
| `--output-dir`, `--generated-dataset-dir`, `--save-generated-bugs`, `--append-to-exam-benchmark` | Çıktılar |
| `--validate-dataset`, `--config`, `--verbose` | Diğer |

---

## 10. `configs/`

### `game_config.yaml`

| Bölüm | İçerik |
|---|---|
| `self_play` | Tur sayısı, sınav aralığı, son ders listesi boyutu (6), ELO başlangıcı (1200) ve K (32), görünürlük ayarları, `strict_llm` |
| `referee` | 1–2 test kuralı, zaman aşımı (3 sn), ödül tablosu |
| `memory` | Arka uç, klasör, `top_k_memories` (4), Cognee/embedding ayarları, otomatik dışa aktarma |
| `llm` | Mod, zaman aşımı, `num_ctx` (8192), Saldırgan (sıcaklık 0.7) ve Defender (sıcaklık 0.2) modelleri |
| `datasets` | Arena ve sınav setlerinin yolu, üretilen bug klasörü |
| `logging` | Çıktı dosyalarının yolu |

### `prompts/attacker_prompt.yaml`, `prompts/defender_prompt.yaml`
Her biri `agent_role`, `version` ve `prompt_sections` altında 5 bölüm içerir: `task`, `recipe`, `output`
(beklenen JSON alanları), `validation` (kontrol listesi), `examples` (örnek girdi/çıktı). Prompt'u değiştirmek için
kod değil bu dosyalar düzenlenir.

---

## 11. Çıktı dosyaları

| Dosya | İçerik |
|---|---|
| `outputs/self_play_turns.jsonl` | Her satır bir tur (`TurnRecord`) |
| `outputs/external_exams.json` | Tüm sınavların sonuçları (`ExamResult` listesi) |
| `outputs/pre_post_comparison.json` / `.md` | İlk ve son sınavın karşılaştırması |
| `outputs/scoreboard_summary.json` | Kazanma sayıları, ELO, reddedilen turlar, LLM hataları, Defender oranları, hafıza bilgisi |
| `outputs/memory_learning_report.json` | Ajanların ne öğrendiği ve hafıza sağlığı |
| `memory_store/ares_episodic_graph.sqlite3`, `cognee_portable_graph.json` | Hafızanın kendisi |
| `generated_datasets/generated_bugs.jsonl`, `generated_exam_benchmark.json`, `dataset_manifest.json` | Doğrulanmış bug'lar |

---

## 12. `tests/`

| Dosya | Neyi test eder |
|---|---|
| `test_ares_platform.py` | Platformun genel davranışı: Hakem kuralları, kör mod, prompt'lar, hafıza içe/dışa aktarma, 25 turluk uçtan uca LangGraph koşusu, sınavlar, bug deposu |
| `test_new_datasets.py` | QuixBugs / Agent-Green / CleanVul yükleyicileri |
| `test_referee_gate.py` | Hakem kapısı: reddedilen saldırının Defender'a gitmemesi, ELO cezası, LLM hatasının ayrı sayılması, eski hafıza derslerinin ayıklanması, Saldırgan hafıza sınırı, temiz kontrol soruları, öğrenme raporu |

Çalıştırmak için:

```powershell
uv run pytest -q
```

---

## 13. Bilinmesi gerekenler ve zayıf noktalar

- **Öğrenme yalnızca prompt üzerinden olur.** Model ağırlıkları değişmez. Hafızadan gelen dersler kötüyse ya da prompt'a sığmıyorsa öğrenme olmaz, hatta kötüleşebilir.
- **Bağlam penceresi.** 68 turluk koşular `num_ctx=4096` ile yapıldı. Hafıza dolunca prompt tahminen 3,2–3,5 bin token oluyor; cevap payıyla bu sınırı aşabilir. Ollama taşan prompt'un başını, yani kuralları sessizce keser. `--num-ctx 8192` önerilir.
- **Az geçerli saldırı.** Eski koşularda turların yalnızca %12–21'inde saldırı 1–2 test kuralına uydu. Hakem kapısından sonra Defender yalnızca bu turlarda oynuyor, yani öğrenecek az örneği var.
- **Sınav boyutu.** Varsayılan sınav artık 50 soru, yani 1 soru 2 puan. Eskiden 6 soruydu ve 1 soru 16,7 puan ediyordu. Tek koşudan çıkan küçük farklar yine de gürültü olabilir.
- **Varsayılan Arena seti küçük (8 problem).** 68 turluk koşular ayrı bir 68 problemlik dosyayla yapıldı.
- **Cognee.** Paket kurulu ve erişilebilir değilse sistem `local_graph` ile çalışır. Bunu açıkça raporlar ve sahtelemez.
