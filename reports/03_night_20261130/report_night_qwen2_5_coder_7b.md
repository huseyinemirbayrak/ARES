# ARES Gece Koşusu — qwen2.5-coder:7b

- Durum: **tamamlandı**, süre 42 dk, deneme 1
- Ayarlar: 68 tur, sınav her 34 turda, num_ctx=6144, LLM zaman aşımı 240 sn, sıfırdan hafıza, local_graph
- Model yükleme: 10.6 sn, toplam 5.27 GB, ekran kartında 4.16 GB
- Ham dosyalar: `outputs\night_20261130\qwen2_5_coder_7b`

## Arena (self-play)

| Ölçüt | Bu gece | Önceki koşu | Fark |
| :--- | ---: | ---: | ---: |
| Toplam tur | 68 | 68 | +0.00 |
| Attacker kazandı | 9 | 7 | +2.00 |
| Defender kazandı | 2 | 48 | -46.00 |
| Berabere | 0 | 13 | -13.00 |
| Hakem kapısında reddedilen saldırı | 57 | n/a | — |
| Attacker LLM hatası (cevap yok) | 0 | n/a | — |
| Defender'a giden tur | 11 | n/a | — |
| Final ELO Attacker | 823.48 | 1101.98 | -278.50 |
| Final ELO Defender | 1017.25 | 1298.02 | -280.77 |
| Geçerli saldırı oranı | %16.18 | %14.71 | +1.47 |
| Defender tam onarım (Defender'a giden turlarda) | %18.18 | %70.59 | -52.41 |
| Defender sınıflandırma (Defender'a giden turlarda) | %27.27 | %63.24 | -35.97 |

Not: Önceki koşuda hakem kapısı yoktu, Defender her turu görüyordu. Defender oranları bu yüzden birebir aynı şeyi ölçmüyor; bu gecekiler sadece geçerli saldırılardan hesaplandı.

Saldırı geçerlilik dağılımı: invalid_no_op_attack=40, invalid_over_broken_attack=17, valid_subtle_attack=11

## Ana sınav (6 bozuk problem + temiz kontroller)

| Sınav | Tam onarım | Bug tespiti | Sınıflandırma | Test geçme | Temiz kontrol geçme | Yanlış alarm | Attacker geçerli |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tur 0 | %16.67 | %33.33 | %33.33 | %73.33 | %66.67 | %33.33 | %33.33 |
| Tur 34 | %33.33 | %50.00 | %33.33 | %86.67 | %66.67 | %33.33 | %33.33 |
| Tur 68 | %33.33 | %33.33 | %33.33 | %86.67 | %50.00 | %50.00 | %66.67 |

| Tur 0 → son sınav farkı | Bu gece | Önceki koşu |
| :--- | ---: | ---: |
| Tam onarım | +16.66 | -16.66 |
| Bug tespiti | +0.00 | -16.66 |
| Sınıflandırma | +0.00 | -16.66 |
| Test geçme | +13.34 | -3.34 |
| Yanlış alarm (düşük iyi) | +16.67 | — |
| Attacker geçerli saldırı | +33.34 | +16.67 |

Not: Sınav 6 problemden oluşuyor, bir problem %16.67 demek. Küçük farklar gürültü olabilir.

## Hafıza: ne öğrendi

- Bölüm (episode): 68, bilgi grafiği 162 düğüm / 392 kenar
- Attacker sonuç dağılımı: {'caught by Defender': 2, 'no_op (all tests passed)': 40, 'over_broken (>2 tests broken)': 17, 'win (evaded Defender)': 9}
- Defender'ın kullanabildiği ders: 11 (doğrulanmış onarım 2, başarısız onarım 9)
- Defender'dan dışlanan bölümler: {'defender_skipped (rejected by referee gate)': 57}
- En büyük prompt: 10510 karakter (~3284 token tahmini)
- Uyarı: Only 16.18% of episodes are valid attacks; the Defender has few real lessons to learn from.
- Tam rapor: `outputs\night_20261130\qwen2_5_coder_7b\memory_learning_report.json`

## Log taraması

- HTTP 400 satırı (genelde prompt bağlam penceresine sığmadı): 0
- LLM çağrısı başarısız satırı: 0
- Zaman aşımı satırı: 0
- Attacker statik doğrulama hatası (kod değişmedi vb.): 13
- Traceback: 0
- Önceki koşu: num_ctx=4096, süre 46 dk
