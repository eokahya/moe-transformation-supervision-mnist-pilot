# MoE Dönüşüm Denetimi Pilotu — Sonuç Raporu

Bu rapor yalnızca kayıtlı çıktılardan otomatik üretilmiştir. Birimler: pp = yüzde puan.

## Karar

**NO_SUPPORT_FOR_BANK**

Kampanya geçerli: evet. Toplam eğitim süresi: 733.4 s (sınır 3600 s).

## Koşu durumları

| koşu | durum | parametre | eğitim (s) | gecikme medyan (ms) |
|---|---|---|---|---|
| seed17_U | COMPLETE | 182956 | 56.4 | 1.657 |
| seed17_S | COMPLETE | 182956 | 54.2 | 1.665 |
| seed17_Cwide | COMPLETE | 183177 | 41.1 | 1.648 |
| seed17_Baux | COMPLETE | 182110 | 30.8 | 0.787 |
| seed17_Bplain | COMPLETE | 181658 | 25.9 | 0.934 |
| seed17_Csmall | COMPLETE | 121486 | 37.3 | 1.540 |
| seed29_U | COMPLETE | 182956 | 54.1 | 1.802 |
| seed29_S | COMPLETE | 182956 | 54.6 | 1.745 |
| seed29_Cwide | COMPLETE | 183177 | 40.0 | 1.581 |
| seed29_Baux | COMPLETE | 182110 | 30.2 | 1.030 |
| seed29_Bplain | COMPLETE | 181658 | 25.8 | 0.831 |
| seed29_Csmall | COMPLETE | 121486 | 37.2 | 1.620 |
| seed43_U | COMPLETE | 182956 | 53.7 | 1.649 |
| seed43_S | COMPLETE | 182956 | 54.5 | 1.767 |
| seed43_Cwide | COMPLETE | 183177 | 39.8 | 2.325 |
| seed43_Baux | COMPLETE | 182110 | 30.5 | 1.004 |
| seed43_Bplain | COMPLETE | 181658 | 25.8 | 0.807 |
| seed43_Csmall | COMPLETE | 121486 | 37.1 | 1.524 |

## Birincil metrik: deterministik yumuşak karışım (τ=0.7), pilot doğruluğu (%)

| kol | seed 17 | seed 29 | seed 43 | ortalama | sert (ort.) | yumuşak τ=1 (ort.) |
|---|---|---|---|---|---|---|
| U | 91.45 | 90.77 | 91.40 | 91.21 | 91.02 | 91.29 |
| S | 95.71 | 95.61 | 95.78 | 95.70 | 95.59 | 95.72 |
| Cwide | 95.84 | 95.93 | 96.58 | 96.11 | 95.97 | 96.13 |
| Baux | 94.67 | 94.45 | 94.50 | 94.54 | 94.54 | 94.54 |
| Bplain | 94.40 | 93.89 | 94.14 | 94.14 | 94.14 | 94.14 |
| Csmall | 95.31 | 95.26 | 95.88 | 95.48 | 95.38 | 95.51 |

## Eşleştirilmiş farklar (pp), koşullu %95 küme-bootstrap GA

| fark | seed 17 | seed 29 | seed 43 | ortalama | %95 GA (betimleyici) | Bonferroni tek yönlü üst sınır (%98,33) |
|---|---|---|---|---|---|---|
| S-U | 4.26 | 4.84 | 4.38 | 4.49 | [3.78, 5.22] | 5.29 |
| S-Cwide | -0.12 | -0.31 | -0.80 | -0.41 | [-0.76, -0.07] | -0.04 |
| S-Baux | 1.04 | 1.16 | 1.27 | 1.16 | [0.61, 1.68] | 1.72 |
| S-Bplain | 1.31 | 1.73 | 1.64 | 1.56 | [0.95, 2.17] | 2.23 |
| S-Csmall | 0.40 | 0.35 | -0.10 | 0.22 | [-0.13, 0.57] | 0.59 |
| S-max(Cwide,Baux,Bplain) | -0.12 | -0.31 | -0.80 | -0.41 | [-0.76, -0.07] | — |

NO_SUPPORT kararı yalnızca Bonferroni düzeltmeli tek yönlü üst sınırları (1 − 0,05/3) kullanır; %95 aralıklar betimleyicidir.

GA'lar 2000 pilot orijinali üzerinden (dört görünüm birlikte), tüm kollarda ve seedlerde aynı yeniden örneklemeyle hesaplanmıştır; 3 eğitilmiş seed koşusuna koşulludur, seed popülasyonu aralığı değildir. Zarf (envelope) karşılaştırması geriye dönük bir kontrol zarfıdır, uygulanabilir bir seçilmiş taban değildir.

Δ_h (sert S−U) = 4.57 pp; Δ_s (yumuşak S−U) = 4.49 pp; MISMATCH_CONSISTENT = False (nedensel kanıt değildir).

### Karar kriterleri

- GO kriteri mean_S_minus_U_ge_0.50pp: sağlandı
- GO kriteri ci_lower_S_minus_U_gt_0: sağlandı
- GO kriteri envelope_mean_ge_1.00pp: sağlanmadı
- GO kriteri mean_S_minus_Cwide_ge_1.00pp: sağlanmadı
- GO kriteri all_seed_S_minus_Cwide_gt_0: sağlanmadı
- GO kriteri mean_S_minus_Baux_ge_1.00pp: sağlandı
- GO kriteri all_seed_S_minus_Baux_gt_0: sağlandı
- GO kriteri mean_S_minus_Bplain_ge_1.00pp: sağlandı
- GO kriteri all_seed_S_minus_Bplain_gt_0: sağlandı
- NO_SUPPORT (Cwide): control_ge_S_all_seeds=True, bonferroni_upper_S_minus_control_lt_1.00pp=True, bonferroni_upper_pp=-0.03604166666660391
- NO_SUPPORT (Baux): control_ge_S_all_seeds=False, bonferroni_upper_S_minus_control_lt_1.00pp=False, bonferroni_upper_pp=1.7208333333332357
- NO_SUPPORT (Bplain): control_ge_S_all_seeds=False, bonferroni_upper_S_minus_control_lt_1.00pp=False, bonferroni_upper_pp=2.2264583333332073

## Yönlendirme tanıları (pilot, seed ortalaması)

| kol | kapı doğruluğu (%) | gerçek-etiket rotası (%) | ort. derangement düşüşü sert/yumuşak (pp) |
|---|---|---|---|
| U | 38.09 | 66.83 | 48.72 / 48.46 |
| S | 98.10 | 96.52 | 68.69 / 68.63 |
| Cwide | 98.64 | 96.58 | 61.34 / 61.31 |
| Baux | 98.63 | — | — |
| Bplain | — | — | — |
| Csmall | 98.30 | 96.05 | 61.29 / 61.27 |

U'nun kanal eşlemesi yalnızca doğrulama kümesinde 24 permütasyonla uydurulup pilota değiştirilmeden uygulanmıştır. Gerçek-etiket rotası bir üst sınır değildir. Pozitif yanlış-rota maliyeti öğrenilmiş bağımlılığı betimler; zorunluluk veya grup temsili kanıtı değildir.

## Sınırlamalar

- Sabit tarifli keşif pilotu: 3 seed, tek bölme, MNIST C4; eşdeğerlik, anlamlılık, nedensellik, seyrek hızlanma veya örnek verimliliği iddiası yoktur.
- Parametre eşleştirmesi FLOP/gecikme eşleştirmesi değildir; MoE kolları tüm uzmanları yoğun çalıştırır (sert çıktı dahil). C-small toplam parametrede eşleştirilmemiştir.
- Doğrulama metrikleri yalnızca tanısaldır; model/kontrol noktası seçimi yapılmamıştır (epoch 20).
- MPS sonuçları bit düzeyinde deterministik olmayabilir.
