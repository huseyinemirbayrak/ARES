# ARES dış sınav: eşleştirilmiş bootstrap ve McNemar raporu

Yöntem: her koşunun İLK ve SON sınavı problem bazında eşleştirildi. Fark = son − ilk (yüzde puan). %95 aralık: problemler yerine konarak yeniden örneklenen yüzdelik bootstrap (10000 örnek, seed=42). McNemar: kesin (binom) iki yönlü test, kazanç = 0→1, kayıp = 1→0 olan problemler. Aralık sıfırı içeriyorsa "kanıtlanamadı", içermiyorsa "anlamlı".

## Kullanılan sınav checkpoint'leri

| Koşu | Klasör | Mevcut sınavlar (tur) | Kullanılan: ilk → son | Eşleşen problem |
|---|---|---|---|---|
| on | `outputs\exp_100_allnew\llama3_1_8b_on` | T0, T100 | T0 → T100 | 57 |
| off | `outputs\exp_100_allnew\llama3_1_8b_off` | T0, T100 | T0 → T100 | 57 |

Ara sınavlar kullanılmaz; yalnızca ilk ve son sınav karşılaştırılır.

## Koşu `on`: T0 → T100

| Metrik | İlk | Son | Fark (puan) | %95 aralık | Kazanç / kayıp | McNemar p | Sonuç |
|---|---|---|---|---|---|---|---|
| Tam onarım | %40.4 (23/57) | %43.9 (25/57) | +3.5 | [-12.3, +19.3] | 11 / 9 | 0.824 | kanıtlanamadı |
| Bug tespiti | %70.2 (40/57) | %70.2 (40/57) | +0.0 | [-14.0, +14.0] | 8 / 8 | 1.000 | kanıtlanamadı |
| Sınıflandırma | %40.4 (23/57) | %50.9 (29/57) | +10.5 | [-7.0, +28.1] | 17 / 11 | 0.345 | kanıtlanamadı |
| Attacker geçerli bug | %17.5 (10/57) | %14.0 (8/57) | -3.5 | [-14.0, +7.0] | 4 / 6 | 0.754 | kanıtlanamadı |

## Koşu `off`: T0 → T100

| Metrik | İlk | Son | Fark (puan) | %95 aralık | Kazanç / kayıp | McNemar p | Sonuç |
|---|---|---|---|---|---|---|---|
| Tam onarım | %33.3 (19/57) | %28.1 (16/57) | -5.3 | [-19.3, +8.8] | 7 / 10 | 0.629 | kanıtlanamadı |
| Bug tespiti | %59.6 (34/57) | %66.7 (38/57) | +7.0 | [-7.0, +21.1] | 10 / 6 | 0.454 | kanıtlanamadı |
| Sınıflandırma | %35.1 (20/57) | %29.8 (17/57) | -5.3 | [-19.3, +8.8] | 7 / 10 | 0.629 | kanıtlanamadı |
| Attacker geçerli bug | %14.0 (8/57) | %24.6 (14/57) | +10.5 | [+0.0, +21.1] | 8 / 2 | 0.109 | kanıtlanamadı |

## Fark-farkı: (`on` son − ilk) − (`off` son − ilk)

Her problem için d = (tedavi son − tedavi ilk) − (kontrol son − kontrol ilk); ortalaması ve problemler üzerinden bootstrap aralığı. McNemar burada uygulanmaz.

| Metrik | `on` fark | `off` fark | Fark-farkı | %95 aralık | Sonuç |
|---|---|---|---|---|---|
| Tam onarım | +3.5 | -5.3 | +8.8 | [-12.3, +29.8] | kanıtlanamadı |
| Bug tespiti | +0.0 | +7.0 | -7.0 | [-26.3, +12.3] | kanıtlanamadı |
| Sınıflandırma | +10.5 | -5.3 | +15.8 | [-7.0, +36.8] | kanıtlanamadı |
| Attacker geçerli bug | -3.5 | +10.5 | -14.0 | [-28.1, +0.0] | kanıtlanamadı |

