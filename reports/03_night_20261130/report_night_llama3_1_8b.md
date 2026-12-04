# ARES Gece Koşusu — llama3.1:8b

- Durum: **tamamlandı**, süre 65 dk, deneme 1
- Ayarlar: 68 tur, sınav her 34 turda, num_ctx=6144, LLM zaman aşımı 240 sn, sıfırdan hafıza, local_graph
- Model yükleme: 9.7 sn, toplam 5.91 GB, ekran kartında 4.16 GB
- Ham dosyalar: `outputs\night_20261130\llama3_1_8b`

## Arena (self-play)

| Ölçüt | Bu gece | Önceki koşu | Fark |
| :--- | ---: | ---: | ---: |
| Toplam tur | 68 | 68 | +0.00 |
| Attacker kazandı | 8 | 8 | +0.00 |
| Defender kazandı | 7 | 30 | -23.00 |
| Berabere | 0 | 30 | -30.00 |
| Hakem kapısında reddedilen saldırı | 53 | n/a | — |
| Attacker LLM hatası (cevap yok) | 0 | n/a | — |
| Defender'a giden tur | 15 | n/a | — |
| Final ELO Attacker | 855.12 | 1170.40 | -315.28 |
| Final ELO Defender | 1079.98 | 1229.60 | -149.62 |
| Geçerli saldırı oranı | %22.06 | %20.59 | +1.47 |
| Defender tam onarım (Defender'a giden turlarda) | %46.67 | %44.12 | +2.55 |
| Defender sınıflandırma (Defender'a giden turlarda) | %60.00 | %32.35 | +27.65 |

Not: Önceki koşuda hakem kapısı yoktu, Defender her turu görüyordu. Defender oranları bu yüzden birebir aynı şeyi ölçmüyor; bu gecekiler sadece geçerli saldırılardan hesaplandı.

Saldırı geçerlilik dağılımı: invalid_no_op_attack=26, invalid_over_broken_attack=26, invalid_syntax_or_timeout=1, valid_subtle_attack=15

## Ana sınav (6 bozuk problem + temiz kontroller)

| Sınav | Tam onarım | Bug tespiti | Sınıflandırma | Test geçme | Temiz kontrol geçme | Yanlış alarm | Attacker geçerli |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tur 0 | %33.33 | %83.33 | %66.67 | %83.33 | %16.67 | %83.33 | %50.00 |
| Tur 34 | %83.33 | %100.00 | %50.00 | %93.33 | %33.33 | %66.67 | %16.67 |
| Tur 68 | %33.33 | %100.00 | %83.33 | %80.00 | %33.33 | %66.67 | %66.67 |

| Tur 0 → son sınav farkı | Bu gece | Önceki koşu |
| :--- | ---: | ---: |
| Tam onarım | +0.00 | -16.67 |
| Bug tespiti | +16.67 | -16.66 |
| Sınıflandırma | +16.66 | -16.67 |
| Test geçme | -3.33 | +3.33 |
| Yanlış alarm (düşük iyi) | -16.66 | — |
| Attacker geçerli saldırı | +16.67 | +0.00 |

Not: Sınav 6 problemden oluşuyor, bir problem %16.67 demek. Küçük farklar gürültü olabilir.

## Hafıza: ne öğrendi

- Bölüm (episode): 68, bilgi grafiği 163 düğüm / 392 kenar
- Attacker sonuç dağılımı: {'caught by Defender': 7, 'no_op (all tests passed)': 26, 'over_broken (>2 tests broken)': 26, 'syntax_or_timeout': 1, 'win (evaded Defender)': 8}
- Defender'ın kullanabildiği ders: 15 (doğrulanmış onarım 7, başarısız onarım 8)
- Defender'dan dışlanan bölümler: {'defender_skipped (rejected by referee gate)': 53}
- En büyük prompt: 10748 karakter (~3359 token tahmini)
- Uyarı: Only 22.06% of episodes are valid attacks; the Defender has few real lessons to learn from.
- Tam rapor: `outputs\night_20261130\llama3_1_8b\memory_learning_report.json`

## Log taraması

- HTTP 400 satırı (genelde prompt bağlam penceresine sığmadı): 0
- LLM çağrısı başarısız satırı: 0
- Zaman aşımı satırı: 0
- Attacker statik doğrulama hatası (kod değişmedi vb.): 7
- Traceback: 0
- Önceki koşu: num_ctx=4096, süre 65 dk
