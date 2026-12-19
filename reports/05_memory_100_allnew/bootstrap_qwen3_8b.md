# ARES dış sınav: eşleştirilmiş bootstrap ve McNemar raporu

Yöntem: her koşunun İLK ve SON sınavı problem bazında eşleştirildi. Fark = son − ilk (yüzde puan). %95 aralık: problemler yerine konarak yeniden örneklenen yüzdelik bootstrap (10000 örnek, seed=42). McNemar: kesin (binom) iki yönlü test, kazanç = 0→1, kayıp = 1→0 olan problemler. Aralık sıfırı içeriyorsa "kanıtlanamadı", içermiyorsa "anlamlı".

## Kullanılan sınav checkpoint'leri

| Koşu | Klasör | Mevcut sınavlar (tur) | Kullanılan: ilk → son | Eşleşen problem |
|---|---|---|---|---|
| on | `outputs\exp_100_allnew\qwen3_8b_on` | T0, T100 | T0 → T100 | 57 |
| off | `outputs\exp_100_allnew\qwen3_8b_off` | T0, T100 | T0 → T100 | 57 |

Ara sınavlar kullanılmaz; yalnızca ilk ve son sınav karşılaştırılır.

## Koşu `on`: T0 → T100

| Metrik | İlk | Son | Fark (puan) | %95 aralık | Kazanç / kayıp | McNemar p | Sonuç |
|---|---|---|---|---|---|---|---|
| Tam onarım | %61.4 (35/57) | %61.4 (35/57) | +0.0 | [-10.5, +10.5] | 5 / 5 | 1.000 | kanıtlanamadı |
| Bug tespiti | %54.4 (31/57) | %61.4 (35/57) | +7.0 | [-3.5, +17.5] | 7 / 3 | 0.344 | kanıtlanamadı |
| Sınıflandırma | %38.6 (22/57) | %50.9 (29/57) | +12.3 | [+3.5, +22.8] | 8 / 1 | 0.039 | anlamlı |
| Attacker geçerli bug | %7.0 (4/57) | %8.8 (5/57) | +1.8 | [-3.5, +7.0] | 2 / 1 | 1.000 | kanıtlanamadı |

## Koşu `off`: T0 → T100

| Metrik | İlk | Son | Fark (puan) | %95 aralık | Kazanç / kayıp | McNemar p | Sonuç |
|---|---|---|---|---|---|---|---|
| Tam onarım | %57.9 (33/57) | %57.9 (33/57) | +0.0 | [-10.5, +10.5] | 5 / 5 | 1.000 | kanıtlanamadı |
| Bug tespiti | %50.9 (29/57) | %54.4 (31/57) | +3.5 | [-5.3, +12.3] | 4 / 2 | 0.688 | kanıtlanamadı |
| Sınıflandırma | %40.4 (23/57) | %40.4 (23/57) | +0.0 | [-7.0, +7.0] | 2 / 2 | 1.000 | kanıtlanamadı |
| Attacker geçerli bug | %7.0 (4/57) | %14.0 (8/57) | +7.0 | [+1.8, +14.0] | 4 / 0 | 0.125 | anlamlı |

## Fark-farkı: (`on` son − ilk) − (`off` son − ilk)

Her problem için d = (tedavi son − tedavi ilk) − (kontrol son − kontrol ilk); ortalaması ve problemler üzerinden bootstrap aralığı. McNemar burada uygulanmaz.

| Metrik | `on` fark | `off` fark | Fark-farkı | %95 aralık | Sonuç |
|---|---|---|---|---|---|
| Tam onarım | +0.0 | +0.0 | +0.0 | [-14.0, +14.0] | kanıtlanamadı |
| Bug tespiti | +7.0 | +3.5 | +3.5 | [-8.8, +15.8] | kanıtlanamadı |
| Sınıflandırma | +12.3 | +0.0 | +12.3 | [+1.8, +24.6] | anlamlı |
| Attacker geçerli bug | +1.8 | +7.0 | -5.3 | [-12.3, +0.0] | kanıtlanamadı |

