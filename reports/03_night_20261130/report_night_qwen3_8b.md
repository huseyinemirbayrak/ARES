# ARES Gece Koşusu — qwen3:8b

- Durum: **tamamlandı**, süre 102 dk, deneme 1
- Ayarlar: 68 tur, sınav her 34 turda, num_ctx=6144, LLM zaman aşımı 240 sn, sıfırdan hafıza, local_graph
- Model yükleme: 9.0 sn, toplam 6.3 GB, ekran kartında 4.29 GB
- Ham dosyalar: `outputs\night_20261130\qwen3_8b`

## Arena (self-play)

| Ölçüt | Bu gece | Önceki koşu | Fark |
| :--- | ---: | ---: | ---: |
| Toplam tur | 68 | 68 | +0.00 |
| Attacker kazandı | 7 | 7 | +0.00 |
| Defender kazandı | 2 | 46 | -44.00 |
| Berabere | 0 | 15 | -15.00 |
| Hakem kapısında reddedilen saldırı | 59 | n/a | — |
| Attacker LLM hatası (cevap yok) | 0 | n/a | — |
| Defender'a giden tur | 9 | n/a | — |
| Final ELO Attacker | 863.10 | 1107.63 | -244.53 |
| Final ELO Defender | 1048.99 | 1292.37 | -243.38 |
| Geçerli saldırı oranı | %13.24 | %11.76 | +1.48 |
| Defender tam onarım (Defender'a giden turlarda) | %22.22 | %67.65 | -45.43 |
| Defender sınıflandırma (Defender'a giden turlarda) | %33.33 | %48.53 | -15.20 |

Not: Önceki koşuda hakem kapısı yoktu, Defender her turu görüyordu. Defender oranları bu yüzden birebir aynı şeyi ölçmüyor; bu gecekiler sadece geçerli saldırılardan hesaplandı.

Saldırı geçerlilik dağılımı: invalid_no_op_attack=50, invalid_over_broken_attack=9, valid_subtle_attack=9

## Ana sınav (6 bozuk problem + temiz kontroller)

| Sınav | Tam onarım | Bug tespiti | Sınıflandırma | Test geçme | Temiz kontrol geçme | Yanlış alarm | Attacker geçerli |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tur 0 | %66.67 | %83.33 | %50.00 | %93.33 | %33.33 | %66.67 | %16.67 |
| Tur 34 | %66.67 | %83.33 | %50.00 | %83.33 | %33.33 | %66.67 | %33.33 |
| Tur 68 | %50.00 | %100.00 | %66.67 | %90.00 | %33.33 | %66.67 | %33.33 |

| Tur 0 → son sınav farkı | Bu gece | Önceki koşu |
| :--- | ---: | ---: |
| Tam onarım | -16.67 | -50.00 |
| Bug tespiti | +16.67 | -33.33 |
| Sınıflandırma | +16.67 | -33.34 |
| Test geçme | -3.33 | -20.00 |
| Yanlış alarm (düşük iyi) | +0.00 | — |
| Attacker geçerli saldırı | +16.66 | +0.00 |

Not: Sınav 6 problemden oluşuyor, bir problem %16.67 demek. Küçük farklar gürültü olabilir.

## Hafıza: ne öğrendi

- Bölüm (episode): 68, bilgi grafiği 160 düğüm / 391 kenar
- Attacker sonuç dağılımı: {'caught by Defender': 2, 'no_op (all tests passed)': 50, 'win (evaded Defender)': 7, 'over_broken (>2 tests broken)': 9}
- Defender'ın kullanabildiği ders: 9 (doğrulanmış onarım 2, başarısız onarım 7)
- Defender'dan dışlanan bölümler: {'defender_skipped (rejected by referee gate)': 59}
- En büyük prompt: 10935 karakter (~3417 token tahmini)
- Uyarı: Only 13.24% of episodes are valid attacks; the Defender has few real lessons to learn from.
- Tam rapor: `outputs\night_20261130\qwen3_8b\memory_learning_report.json`

## Log taraması

- HTTP 400 satırı (genelde prompt bağlam penceresine sığmadı): 0
- LLM çağrısı başarısız satırı: 1
- Zaman aşımı satırı: 0
- Attacker statik doğrulama hatası (kod değişmedi vb.): 60
- Traceback: 0
- Önceki koşu: num_ctx=4096, süre 118 dk
