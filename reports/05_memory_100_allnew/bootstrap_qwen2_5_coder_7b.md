# ARES dış sınav: eşleştirilmiş bootstrap ve McNemar raporu

Yöntem: her koşunun İLK ve SON sınavı problem bazında eşleştirildi. Fark = son − ilk (yüzde puan). %95 aralık: problemler yerine konarak yeniden örneklenen yüzdelik bootstrap (10000 örnek, seed=42). McNemar: kesin (binom) iki yönlü test, kazanç = 0→1, kayıp = 1→0 olan problemler. Aralık sıfırı içeriyorsa "kanıtlanamadı", içermiyorsa "anlamlı".

## Kullanılan sınav checkpoint'leri

| Koşu | Klasör | Mevcut sınavlar (tur) | Kullanılan: ilk → son | Eşleşen problem |
|---|---|---|---|---|
| on | `outputs\exp_100_allnew\qwen2_5_coder_7b_on` | T0, T100 | T0 → T100 | 57 |
| off | `outputs\exp_100_allnew\qwen2_5_coder_7b_off` | T0, T100 | T0 → T100 | 57 |

Ara sınavlar kullanılmaz; yalnızca ilk ve son sınav karşılaştırılır.

## Koşu `on`: T0 → T100

| Metrik | İlk | Son | Fark (puan) | %95 aralık | Kazanç / kayıp | McNemar p | Sonuç |
|---|---|---|---|---|---|---|---|
| Tam onarım | %47.4 (27/57) | %61.4 (35/57) | +14.0 | [+1.8, +28.1] | 12 / 4 | 0.077 | anlamlı |
| Bug tespiti | %49.1 (28/57) | %63.2 (36/57) | +14.0 | [+1.8, +26.3] | 11 / 3 | 0.057 | anlamlı |
| Sınıflandırma | %35.1 (20/57) | %57.9 (33/57) | +22.8 | [+10.5, +35.1] | 15 / 2 | 0.002 | anlamlı |
| Attacker geçerli bug | %12.3 (7/57) | %7.0 (4/57) | -5.3 | [-14.0, +3.5] | 2 / 5 | 0.453 | kanıtlanamadı |

## Koşu `off`: T0 → T100

| Metrik | İlk | Son | Fark (puan) | %95 aralık | Kazanç / kayıp | McNemar p | Sonuç |
|---|---|---|---|---|---|---|---|
| Tam onarım | %57.9 (33/57) | %64.9 (37/57) | +7.0 | [-5.3, +19.3] | 9 / 5 | 0.424 | kanıtlanamadı |
| Bug tespiti | %50.9 (29/57) | %52.6 (30/57) | +1.8 | [-12.3, +15.8] | 9 / 8 | 1.000 | kanıtlanamadı |
| Sınıflandırma | %35.1 (20/57) | %42.1 (24/57) | +7.0 | [-7.0, +21.1] | 11 / 7 | 0.481 | kanıtlanamadı |
| Attacker geçerli bug | %12.3 (7/57) | %17.5 (10/57) | +5.3 | [-8.8, +19.3] | 10 / 7 | 0.629 | kanıtlanamadı |

## Fark-farkı: (`on` son − ilk) − (`off` son − ilk)

Her problem için d = (tedavi son − tedavi ilk) − (kontrol son − kontrol ilk); ortalaması ve problemler üzerinden bootstrap aralığı. McNemar burada uygulanmaz.

| Metrik | `on` fark | `off` fark | Fark-farkı | %95 aralık | Sonuç |
|---|---|---|---|---|---|
| Tam onarım | +14.0 | +7.0 | +7.0 | [-12.3, +26.3] | kanıtlanamadı |
| Bug tespiti | +14.0 | +1.8 | +12.3 | [-5.3, +29.8] | kanıtlanamadı |
| Sınıflandırma | +22.8 | +7.0 | +15.8 | [-1.8, +35.1] | kanıtlanamadı |
| Attacker geçerli bug | -5.3 | +5.3 | -10.5 | [-29.8, +8.8] | kanıtlanamadı |

