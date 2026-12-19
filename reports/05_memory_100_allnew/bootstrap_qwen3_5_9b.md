# ARES dış sınav: eşleştirilmiş bootstrap ve McNemar raporu

Yöntem: her koşunun İLK ve SON sınavı problem bazında eşleştirildi. Fark = son − ilk (yüzde puan). %95 aralık: problemler yerine konarak yeniden örneklenen yüzdelik bootstrap (10000 örnek, seed=42). McNemar: kesin (binom) iki yönlü test, kazanç = 0→1, kayıp = 1→0 olan problemler. Aralık sıfırı içeriyorsa "kanıtlanamadı", içermiyorsa "anlamlı".

## Kullanılan sınav checkpoint'leri

| Koşu | Klasör | Mevcut sınavlar (tur) | Kullanılan: ilk → son | Eşleşen problem |
|---|---|---|---|---|
| on | `outputs\exp_100_allnew\qwen3_5_9b_on` | T0, T100 | T0 → T100 | 57 |

Ara sınavlar kullanılmaz; yalnızca ilk ve son sınav karşılaştırılır.

## Koşu `on`: T0 → T100

| Metrik | İlk | Son | Fark (puan) | %95 aralık | Kazanç / kayıp | McNemar p | Sonuç |
|---|---|---|---|---|---|---|---|
| Tam onarım | %71.9 (41/57) | %70.2 (40/57) | -1.8 | [-14.0, +10.5] | 6 / 7 | 1.000 | kanıtlanamadı |
| Bug tespiti | %63.2 (36/57) | %68.4 (39/57) | +5.3 | [-10.5, +21.1] | 12 / 9 | 0.664 | kanıtlanamadı |
| Sınıflandırma | %49.1 (28/57) | %45.6 (26/57) | -3.5 | [-21.1, +14.0] | 11 / 13 | 0.839 | kanıtlanamadı |
| Attacker geçerli bug | %22.8 (13/57) | %21.1 (12/57) | -1.8 | [-12.3, +8.8] | 4 / 5 | 1.000 | kanıtlanamadı |

