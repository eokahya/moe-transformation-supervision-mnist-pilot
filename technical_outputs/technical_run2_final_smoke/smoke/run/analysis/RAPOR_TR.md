# MoE Dönüşüm Denetimi Pilotu — Sonuç Raporu (TEKNİK DUMAN TESTİ — BİLİMSEL SONUÇ DEĞİLDİR)

Bu rapor yalnızca kayıtlı çıktılardan otomatik üretilmiştir. Birimler: pp = yüzde puan.

## Karar

**NOT_APPLICABLE_TECHNICAL_SMOKE**

(Teknik veride kural çıktısı: NO_SUPPORT_FOR_BANK; yorumlanmamalıdır.)

Kampanya geçerli: evet. Toplam eğitim süresi: 7.2 s (sınır 600 s).

## Koşu durumları

| koşu | durum | parametre | eğitim (s) | gecikme medyan (ms) |
|---|---|---|---|---|
| seed9001_U | COMPLETE | 182956 | 3.1 | 2.124 |
| seed9001_S | COMPLETE | 182956 | 0.2 | 1.608 |
| seed9001_Cwide | COMPLETE | 183177 | 1.5 | 1.914 |
| seed9001_Baux | COMPLETE | 182110 | 0.9 | 1.285 |
| seed9001_Bplain | COMPLETE | 181658 | 0.3 | 1.699 |
| seed9001_Csmall | COMPLETE | 121486 | 0.3 | 1.950 |

## Birincil metrik: deterministik yumuşak karışım (τ=0.7), pilot doğruluğu (%)

| kol | seed 9001 | ortalama | sert (ort.) | yumuşak τ=1 (ort.) |
|---|---|---|---|---|
| U | 12.50 | 12.50 | 12.50 | 12.50 |
| S | 12.50 | 12.50 | 15.62 | 12.50 |
| Cwide | 12.50 | 12.50 | 12.50 | 12.50 |
| Baux | 12.50 | 12.50 | 12.50 | 12.50 |
| Bplain | 12.50 | 12.50 | 12.50 | 12.50 |
| Csmall | 12.50 | 12.50 | 12.50 | 12.50 |

## Eşleştirilmiş farklar (pp), koşullu %95 küme-bootstrap GA

| fark | seed 9001 | ortalama | %95 GA (betimleyici) | Bonferroni tek yönlü üst sınır (%98,33) |
|---|---|---|---|---|
| S-U | 0.00 | 0.00 | [0.00, 0.00] | 0.00 |
| S-Cwide | 0.00 | 0.00 | [0.00, 0.00] | 0.00 |
| S-Baux | 0.00 | 0.00 | [0.00, 0.00] | 0.00 |
| S-Bplain | 0.00 | 0.00 | [0.00, 0.00] | 0.00 |
| S-Csmall | 0.00 | 0.00 | [0.00, 0.00] | 0.00 |
| S-max(Cwide,Baux,Bplain) | 0.00 | 0.00 | [0.00, 0.00] | — |

NO_SUPPORT kararı yalnızca Bonferroni düzeltmeli tek yönlü üst sınırları (1 − 0,05/3) kullanır; %95 aralıklar betimleyicidir.

GA'lar 2000 pilot orijinali üzerinden (dört görünüm birlikte), tüm kollarda ve seedlerde aynı yeniden örneklemeyle hesaplanmıştır; 3 eğitilmiş seed koşusuna koşulludur, seed popülasyonu aralığı değildir. Zarf (envelope) karşılaştırması geriye dönük bir kontrol zarfıdır, uygulanabilir bir seçilmiş taban değildir.

Δ_h (sert S−U) = 3.12 pp; Δ_s (yumuşak S−U) = 0.00 pp; MISMATCH_CONSISTENT = True (nedensel kanıt değildir).

### Karar kriterleri

- GO kriteri mean_S_minus_U_ge_0.50pp: sağlanmadı
- GO kriteri ci_lower_S_minus_U_gt_0: sağlanmadı
- GO kriteri envelope_mean_ge_1.00pp: sağlanmadı
- GO kriteri mean_S_minus_Cwide_ge_1.00pp: sağlanmadı
- GO kriteri all_seed_S_minus_Cwide_gt_0: sağlanmadı
- GO kriteri mean_S_minus_Baux_ge_1.00pp: sağlanmadı
- GO kriteri all_seed_S_minus_Baux_gt_0: sağlanmadı
- GO kriteri mean_S_minus_Bplain_ge_1.00pp: sağlanmadı
- GO kriteri all_seed_S_minus_Bplain_gt_0: sağlanmadı
- NO_SUPPORT (Cwide): control_ge_S_all_seeds=True, bonferroni_upper_S_minus_control_lt_1.00pp=True, bonferroni_upper_pp=0.0
- NO_SUPPORT (Baux): control_ge_S_all_seeds=True, bonferroni_upper_S_minus_control_lt_1.00pp=True, bonferroni_upper_pp=0.0
- NO_SUPPORT (Bplain): control_ge_S_all_seeds=True, bonferroni_upper_S_minus_control_lt_1.00pp=True, bonferroni_upper_pp=0.0

## Yönlendirme tanıları (pilot, seed ortalaması)

| kol | kapı doğruluğu (%) | gerçek-etiket rotası (%) | ort. derangement düşüşü sert/yumuşak (pp) |
|---|---|---|---|
| U | 28.12 | 15.62 | -5.21 / -1.04 |
| S | 71.88 | 15.62 | -1.04 / 0.00 |
| Cwide | 75.00 | 12.50 | 0.00 / 0.00 |
| Baux | 50.00 | — | — |
| Bplain | — | — | — |
| Csmall | 71.88 | 12.50 | 0.00 / 0.00 |

U'nun kanal eşlemesi yalnızca doğrulama kümesinde 24 permütasyonla uydurulup pilota değiştirilmeden uygulanmıştır. Gerçek-etiket rotası bir üst sınır değildir. Pozitif yanlış-rota maliyeti öğrenilmiş bağımlılığı betimler; zorunluluk veya grup temsili kanıtı değildir.

## Sınırlamalar

- Sabit tarifli keşif pilotu: 3 seed, tek bölme, MNIST C4; eşdeğerlik, anlamlılık, nedensellik, seyrek hızlanma veya örnek verimliliği iddiası yoktur.
- Parametre eşleştirmesi FLOP/gecikme eşleştirmesi değildir; MoE kolları tüm uzmanları yoğun çalıştırır (sert çıktı dahil). C-small toplam parametrede eşleştirilmemiştir.
- Doğrulama metrikleri yalnızca tanısaldır; model/kontrol noktası seçimi yapılmamıştır (epoch 20).
- MPS sonuçları bit düzeyinde deterministik olmayabilir.
