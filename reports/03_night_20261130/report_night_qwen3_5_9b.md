# ARES Gece Koşusu — qwen3.5:9b

- Durum: **tamamlandı**, süre 251 dk, deneme 1
- Ayarlar: 68 tur, sınav her 34 turda, num_ctx=6144, LLM zaman aşımı 240 sn, sıfırdan hafıza, local_graph
- Model yükleme: 12.7 sn, toplam 6.33 GB, ekran kartında 3.46 GB
- Ham dosyalar: `outputs\night_20261130\qwen3_5_9b`

## Arena (self-play)

| Ölçüt | Bu gece | Önceki koşu | Fark |
| :--- | ---: | ---: | ---: |
| Toplam tur | 68 | 68 | +0.00 |
| Attacker kazandı | 2 | 3 | -1.00 |
| Defender kazandı | 8 | 59 | -51.00 |
| Berabere | 0 | 6 | -6.00 |
| Hakem kapısında reddedilen saldırı | 31 | n/a | — |
| Attacker LLM hatası (cevap yok) | 27 | n/a | — |
| Defender'a giden tur | 10 | n/a | — |
| Final ELO Attacker | 933.30 | 1009.07 | -75.77 |
| Final ELO Defender | 1223.56 | 1390.93 | -167.37 |
| Geçerli saldırı oranı | %14.71 | %17.65 | -2.94 |
| Defender tam onarım (Defender'a giden turlarda) | %80.00 | %86.76 | -6.76 |
| Defender sınıflandırma (Defender'a giden turlarda) | %60.00 | %69.12 | -9.12 |

Not: Önceki koşuda hakem kapısı yoktu, Defender her turu görüyordu. Defender oranları bu yüzden birebir aynı şeyi ölçmüyor; bu gecekiler sadece geçerli saldırılardan hesaplandı.

Saldırı geçerlilik dağılımı: invalid_no_op_attack=45, invalid_over_broken_attack=13, valid_subtle_attack=10

## Ana sınav (6 bozuk problem + temiz kontroller)

| Sınav | Tam onarım | Bug tespiti | Sınıflandırma | Test geçme | Temiz kontrol geçme | Yanlış alarm | Attacker geçerli |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tur 0 | %83.33 | %83.33 | %83.33 | %96.67 | %83.33 | %16.67 | %33.33 |
| Tur 34 | %66.67 | %100.00 | %83.33 | %76.67 | %83.33 | %16.67 | %50.00 |
| Tur 68 | %83.33 | %100.00 | %83.33 | %96.67 | %83.33 | %16.67 | %66.67 |

| Tur 0 → son sınav farkı | Bu gece | Önceki koşu |
| :--- | ---: | ---: |
| Tam onarım | +0.00 | -16.66 |
| Bug tespiti | +16.67 | +0.00 |
| Sınıflandırma | +0.00 | -16.66 |
| Test geçme | +0.00 | -3.34 |
| Yanlış alarm (düşük iyi) | +0.00 | — |
| Attacker geçerli saldırı | +33.34 | -16.67 |

Not: Sınav 6 problemden oluşuyor, bir problem %16.67 demek. Küçük farklar gürültü olabilir.

## Hafıza: ne öğrendi

- Bölüm (episode): 41, bilgi grafiği 109 düğüm / 244 kenar
- Attacker sonuç dağılımı: {'caught by Defender': 8, 'no_op (all tests passed)': 18, 'over_broken (>2 tests broken)': 13, 'win (evaded Defender)': 2}
- Defender'ın kullanabildiği ders: 10 (doğrulanmış onarım 8, başarısız onarım 2)
- Defender'dan dışlanan bölümler: {'defender_skipped (rejected by referee gate)': 31}
- En büyük prompt: 10778 karakter (~3368 token tahmini)
- Uyarı: Only 24.39% of episodes are valid attacks; the Defender has few real lessons to learn from.
- Tam rapor: `outputs\night_20261130\qwen3_5_9b\memory_learning_report.json`

## Log taraması

- HTTP 400 satırı (genelde prompt bağlam penceresine sığmadı): 0
- LLM çağrısı başarısız satırı: 84
- Zaman aşımı satırı: 0
- Attacker statik doğrulama hatası (kod değişmedi vb.): 44
- Traceback: 0
- Önceki koşu: num_ctx=3072, süre 181 dk
