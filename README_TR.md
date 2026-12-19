# Dönüşüm denetimli uzman karışımı: döndürülmüş MNIST'te olumsuz sonuçlanan bir pilot

[English README](README.md)

**[Etkileşimli rehberi deneyin](https://eokahya.github.io/tr/projeler/donus-uzmanlari/)** · Bir rakamı döndürün, dört uzmanı tek bir ortak okuyucuyla karşılaştırın ve sonucu tahmin edin.

Rehberdeki fikirlerin kaynakları arasında [Jacobs ve ark. (1991), yerel uzmanlar](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf), [Cohen ve Welling (2016), eşdeğişkenlik](https://proceedings.mlr.press/v48/cohenc16.html), [Shazeer ve ark. (2017), seyrek yönlendirme](https://arxiv.org/abs/1701.06538) ve [Kaba ve ark. (2023), standart konuma getirme](https://proceedings.mlr.press/v202/kaba23a.html) yer alıyor.

Bu depo, küçük ve önceden kayda geçirilmiş bir deneyin kodunu, testlerini, dondurulmuş protokolünü ve gerçek sonuçlarını içerir. Deneyin sorusu şuydu: Girdiye hangi dönüşün uygulandığı söylenerek eğitilen bir yönlendiricinin (gate) beslediği bağımsız uzman ağlardan oluşan bir "banka", döndürülmüş MNIST rakamlarında güçlü ve daha basit alternatifleri geçer mi?

## Kısaca sonuç

**Bu pilotta yanıt hayır oldu.** Önceden belirlenen karar **NO_SUPPORT_FOR_BANK** idi.

- Yönlendiriciyi dönüş etiketiyle denetlemek, aynı uzman karışımına (MoE) belirgin biçimde yardım etti: doğruluk +4,49 yüzde puan arttı (%91,21'den %95,70'e).
- Ancak parametre sayısı eşlenmiş bir kontrol, üç başlangıç tohumunun (seed) üçünde de denetimli bankadan iyi sonuç verdi: %96,11'e karşı %95,70, yani −0,41 yüzde puan. Bu kontrolün bağımsız uzman bankası yoktu; girdinin her döndürülmüş kopyasına aynı tek ağ uygulanıyordu.
- Ardından yapılan literatür incelemesi, yeni bir deneyi haklı çıkaracak kadar özgün ve sınanabilir bir mekanizma bulamadı. Bu yüzden araştırma dalı durduruldu (karar: NO-GO).

Bu sınırlı bir sonuçtur: tek veri kümesi (MNIST), tek dönüşüm grubu (90 derecelik dönüşler), tek sabit eğitim reçetesi ve üç seed. Uzman bankalarının veya denetimli yönlendirmenin başka koşullarda hiçbir zaman işe yaramayacağını kanıtlamaz. Gösterdiği şey, bu kontrollü ortamda ek yapının parametre sayısı eşlenmiş güçlü bir alternatifi geçemediğidir.

## Gündelik dille problem

Mektupların 0, 90, 180 veya 270 derece dönmüş geldiği bir posta odası düşünün. İki şekilde örgütlenebilirsiniz.

1. **Dört uzman ve bir dağıtıcı.** Her memur tek bir yöndeki mektupları okumakta iyidir; dağıtıcı her mektuba bakıp hangi memurun okuyacağına karar verir. Eğitim sırasında dağıtıcıya her mektubun ne kadar döndürüldüğünü söylerseniz, iyi dağıtmayı öğrenmesi beklenir.
2. **Mektubu önce düzelten tek bir memur.** Tek bir okuyucu her mektubu önce düz konuma çevirir, sonra okur.

Projenin dayandığı taslak fikir, 1. seçeneğin daha iyi sınıflandıracağıydı: kapısı bilinen dönüşümle denetlenen bir uzman karışımı, daha iyi uzmanlaşmış uzmanlar öğrenir. Adil soru, bunun aynı toplam parametre bütçesiyle 2. seçeneği ve diğer tek-ağ temel modellerini geçip geçmediğidir.

## Sınanan hipotez

Bağımsız uzmanlar üzerinde dönüşüm denetimli yönlendirme şu iki karşılaştırmanın ötesinde doğruluk artışı sağlar:

- dönüş etiketi olmadan eğitilen aynı MoE (denetim yardım ediyor mu?);
- aynı dönüş bilgisini benzer parametre bütçesiyle kullanan güçlü tek-ağ modelleri (ayrı bir uzman bankasına gerek var mı?).

## Yöntem ne yapıyor?

Her rakam dört tam dönüşle gösterilir (0, 90, 180 ve 270 derece, `rot90`). Küçük bir kapı ağı (784 → 128 → 4) ham pikselleri okuyup dört yönlendirme skoru üretir. Dört bağımsız evrişimli uzman sınıf skorları üretir; çıktı, bu logitlerin ağırlıklı karışımıdır.

Eğitimde yönlendirme Gumbel gürültüsüyle rastgeleleştirilir. Sıcaklık 1,5'ten 0,7'ye iner. Kapı üzerinde iki küçük düzenleyici terim vardır. Denge terimi (yığın ortalaması yönlendirme dağılımı ile uniform dağılım arasındaki kare hatanın 0,1 katı), bir yığın içindeki ortalama uzman kullanımını eşit paylara doğru iter. Entropi terimi (örnek başına ortalama yönlendirme entropisinin +0,01 katı; eğitim bunu küçültür) her örnek için daha keskin ve kararlı yönlendirmeyi teşvik eder. İkisi de her uzmanın gerçekten kullanılmasını garanti etmez: denetimsiz U kolunda seed 29'da bir kanal neredeyse hiç kullanılmadı. Denetimli sürümde kapı ayrıca gerçek dönüş etiketine karşı bir çapraz entropi kaybı alır (ağırlık 1). Değerlendirmede birincil tahmin, softmax(z / 0,7) ağırlıklarıyla deterministik karışımdan alınır.

## Neyle karşılaştırıldı?

Altı kolun hepsi aynı veri, reçete ve seedlerle eğitildi. Beşi yaklaşık 182–183 bin parametrelidir.

| Kol | Nedir | Parametre |
|---|---|---|
| U | Dört bağımsız CNN uzmanlı MoE; kapıya dönüş *söylenmez* | 182.956 |
| S | U ile aynı başlangıç ağırlıkları, veri sırası ve gürültü; ek olarak kapının dönüş denetimi | 182.956 |
| Cwide | Aynı denetimli kapı; ancak tek bir ortak ağ, girdinin her aday açıyla geri döndürülmüş hâline uygulanır (öğrenilmiş kanonikleştirme kontrolü) | 183.177 |
| Baux | Sınıf başlığı ve yardımcı dönüş-tahmini başlığı olan tek CNN | 182.110 |
| Bplain | Dönüş başlığı olmayan aynı CNN | 181.658 |
| Csmall | Cwide'ın küçük hâli; yapısal kontrol, parametre eşlenmiş *değil* | 121.486 |

Karar kuralları bilimsel eğitimden önce yazıldı ([PROTOCOL.txt](PROTOCOL.txt) ve [docs/final_pro_amendment.txt](docs/final_pro_amendment.txt)).

- **GO** (bankaya yatırım değer) için şunların hepsi gerekiyordu:
  - S'nin U'yu en az 0,5 puan geçmesi ve %95 aralığın alt sınırının sıfırın üstünde olması;
  - S'nin Cwide, Baux ve Bplain'in her birini ortalamada en az 1 puan ve her seedde geçmesi;
  - S'nin en iyi eşlenmiş kontrolü ortalamada en az 1 puan geçmesi.
- **NO_SUPPORT_FOR_BANK** için şunlar gerekiyordu: eşlenmiş kontrollerden birinin üç seedde de S'ye eşit ya da ondan iyi olması, ve S − kontrol farkının Bonferroni düzeltmeli tek yönlü üst sınırının 1 puanın altında kalması.
- Başarısız veya eksik bir kampanya **INVALID** sayılacaktı. Diğer tüm durumlar **INCONCLUSIVE** olacaktı.

## Sonuçlar

Veri yalnızca resmi MNIST eğitim dosyalarından alındı: 3.000 eğitim, 1.000 doğrulama ve 2.000 pilot değerlendirme orijinali, her biri dört dönüşle. Resmi MNIST test kümesi kullanılmadı. 18 koşunun tamamı Apple M2 Max (MPS) üzerinde 733 saniyede bitti; başarısız koşu veya sonlu olmayan değer görülmedi.

8.000 pilot görünümünde birincil doğruluk (%), kaynak: [results/scientific_v1/analysis/per_run.csv](results/scientific_v1/analysis/per_run.csv)

| Kol | Seed 17 | Seed 29 | Seed 43 | Ortalama |
|---|---|---|---|---|
| U | 91,450 | 90,775 | 91,400 | 91,21 |
| S | 95,713 | 95,613 | 95,775 | **95,70** |
| Cwide | 95,838 | 95,925 | 96,575 | **96,11** |
| Baux | 94,675 | 94,450 | 94,500 | 94,54 |
| Bplain | 94,400 | 93,888 | 94,138 | 94,14 |
| Csmall | 95,313 | 95,263 | 95,875 | 95,48 |

Eşleştirilmiş farklar (yüzde puan), kaynak: [contrasts.csv](results/scientific_v1/analysis/contrasts.csv) ve [RAPOR_TR.md](results/scientific_v1/analysis/RAPOR_TR.md). Aralıklar, 2.000 orijinal üzerinde 10.000 eşleştirilmiş küme-bootstrap yeniden örneklemesinden gelir.

| Fark | Ortalama | %95 aralık (betimleyici) | Düzeltilmiş tek yönlü üst sınır (%98,33) |
|---|---|---|---|
| S − U | +4,49 | [3,78; 5,22] | 5,29 |
| S − Cwide | −0,41 | [−0,76; −0,07] | −0,04 |
| S − Baux | +1,16 | [0,61; 1,68] | 1,72 |
| S − Bplain | +1,56 | [0,95; 2,17] | 2,23 |
| S − Csmall | +0,22 | [−0,13; 0,57] | 0,59 |

Cwide her seedde en az S kadar doğruydu; düzeltilmiş üst sınırı da (−0,04) +1 puanın altında kaldı. Yani yalnızca GO ölçütü kaçırılmadı, önceden belirlenen NO_SUPPORT ölçütü de sağlandı.

![Kollara göre birincil doğruluk](results/scientific_v1/analysis/plots/primary_accuracy.png)

![Eşleştirilmiş farklar](results/scientific_v1/analysis/plots/contrasts.png)

Yönlendirme tanıları, dönüşüm başına doğruluk ve uzmanları yer değiştirme ("derangement") testleri dahil tüm metrikler [results/scientific_v1/analysis/metrics.json](results/scientific_v1/analysis/metrics.json) dosyasındadır.

## Neden devam edilmedi?

- Denetim etkisi (S − U) bu düzende gerçek, ama bağımsız bir uzman bankası gerektirmiyor: aynı bütçeli, ağırlıkları paylaşan kanonikleştirici ağ biraz daha iyi sonuç verdi.
- Pilottan sonra yapılan hedefli (sistematik olmayan) literatür incelemesi, kaynak kaydında belgelenen okuma derinliklerinde 27 birincil kaynak kaydına başvurdu (hepsi tam metin okunmadı) ve dört aday devam fikrini değerlendirdi. Hiçbiri, "bağımsız uzmanlar üzerinde denetimli yönlendirme"yi bilinen açıklamalardan ayıracak yanlışlanabilir bir öngörü üretmedi. Bu açıklamalar: öğrenilmiş kanonikleştirme, yardımcı-etiket gürültüsü, kapasite ve optimizasyon etkileri.
- Böyle bir öngörü olmadan daha fazla seed, yeni veri kümeleri veya hiperparametre taraması, yalnızca sonucun tersine dönmesini aramak olurdu. Bu daldaki yeni deneyler için karar NO-GO oldu; bkz. [literature_review_2026_11_01/KARAR_TR.txt](literature_review_2026_11_01/KARAR_TR.txt).

## Üç kanıt türü ayrı tutuldu

1. **Bilimsel deney.** Bu, `results/scientific_v1/` altındaki dondurulmuş 18 koşuluk pilottur. Kod, test, yapılandırma, protokol, veri ve bölme özetleri eğitimden önce [freeze/FREEZE_MANIFEST.json](freeze/FREEZE_MANIFEST.json) içine kaydedildi. Sonuçlar görüldükten sonra hiçbir şey değiştirilmedi veya yeniden çalıştırılmadı.
2. **Mühendislik kontrolleri.** Bunlar kodun protokolde yazanı yaptığını gösterir; hipotez lehine veya aleyhine kanıt değildir:
   - gerçek MPS kontrolleri dahil 74 birim testi;
   - CPU/MPS uyumu;
   - her kol için 32 görüntülük ezberleme testi;
   - çalışma süresi ölçümü;
   - ayrı bir teknik veri kümesinde uçtan uca deneme koşusu.

   Çıktılar `technical_outputs/` altında, ayrıntılar [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) içindedir. Süre ölçümü ve ezberleme testi, son üç yerel koruma düzenlemesinden hemen önceki kodla yapıldı; rapor bunu açıkça belirtir.
3. **Yorum ve değerlendirme.** Sonuç sonrası incelemeler (`reviews/`; yapay zekâ modeli incelemelerinin koordinatör özetleri, döküm değil), literatür incelemesi (`literature_review_2026_11_01/`) ve yatırım kararı bu gruptadır. Bunlar veriler üzerine kurulmuş gerekçeli görüşlerdir, ek deney değildir.

## Sınırlamalar

- **Küçük ölçek:** tek veri kümesi, tek bölme, tek dönüşüm grubu, üç seed ve ayar yapılmamış tek sabit reçete. Aralıklar eğitilmiş üç modele koşulludur; olası seedlerin popülasyonu için aralık değildir.
- **Açıklanmamış mekanizma:** S − U kazancının kaynağı ayrıştırılmadı. Yönlendirme dengesi, küresel gradyan kırpması (kapı kaybını uzman güncellemelerine bağlar) ve optimizasyon etkileri olası katkılardır. U'nun uzman kullanımı dengesizdi; seed 29'da bir kanal neredeyse hiç kullanılmadı.
- **Parametre, hesaplama değildir:** MoE kolları dört uzmanı da yoğun çalıştırır; bu yüzden verimlilik veya seyrek çıkarım iddiası yoktur.
- **Eşdeğerlik iddiası yok:** Csmall'ın S'ye yakınlığı, ikisinin eşdeğer olduğunu göstermez.
- **Sınanmamış taslak iddiaları:** asıl taslaktaki indirgenemez temsil (irrep) sektörleri, uzman sayısı yasaları ve etiket verimliliği gibi geniş iddialar burada sınanmadı.

## Depo haritası

| Yol | İçerik |
|---|---|
| `mts/` | Uygulama: veri yükleme ve bölme, rastgelelik akışları, modeller, eğitim, çıkarım, metrikler ve bootstrap, dondurma, kampanya yürütücü, analiz. |
| `tests/` | `unittest` test takımı (74 test). |
| `PROTOCOL.txt`, `docs/protocol_candidate.txt`, `docs/final_pro_amendment.txt`, `docs/implementation_handoff.txt` | Eğitimden önce sabitlenen tasarım; çelişkide son ek geçerlidir. |
| `freeze/FREEZE_MANIFEST.json` | Dondurma anındaki kod, test, yapılandırma, protokol, veri, bölme ve ortam özetleri. |
| `results/scientific_v1/` | Koşu durumu, koşu başına epoch kayıtları ve manifestler, pilot manifesti, koordinatör bütünlük denetimi ve `analysis/` (metrikler, CSV tabloları, grafikler, Türkçe rapor). |
| `technical_outputs/` | Mühendislik kontrolü çıktıları (ezberleme, süre ölçümü, deneme koşusu). |
| `IMPLEMENTATION_REPORT.md` | Uygulama aşamasının teknik raporu (İngilizce). |
| `SONUC_VE_KARAR_TR.txt` | Pilot sonucunun ve kararın Türkçe özeti. |
| `docs/COORDINATOR_AUDIT.txt` | Bağımsız bütünlük ve yeniden sayım kontrolleri, yorum sınırları. |
| `docs/NOVELTY_GATE_TR.txt`, `docs/research_backlog.txt`, `docs/literature_checked.txt` | Devam çalışması koşulları, ertelenen fikirler ve ilk literatür kontrolleri. |
| `reviews/` | Tasarım tartışmasının ve sonuç sonrası incelemelerin koordinatör özetleri. |
| `literature_review_2026_11_01/` | Takip literatür incelemesi: karar, aday fikirler, analitik kontroller ve okuma derinliğiyle birlikte 27 birincil kaynak kaydı. |

## Yeniden çalıştırma

**Bağımlılıklar.** Proje Python 3.11.13, PyTorch 2.6.0, NumPy 2.4.6 ve Matplotlib 3.11.1 kaydetti. Bilimsel koşu, MPS arka ucuyla bir Apple Silicon Mac'te yapıldı. Yürütücü sessizce CPU'ya geçmeyi reddeder; bu yüzden `PYTORCH_ENABLE_MPS_FALLBACK` ayarlanmamalıdır. Başka bağımlılık yoktur: MNIST doğrudan ham IDX dosyalarından okunur, torchvision gerekmez.

**Veri.** Resmi MNIST eğitim dosyalarını (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`) kendiniz indirin. Test dosyaları hiç kullanılmaz. Özgün yollar `mts/config.py` içinde (`images_path`, `labels_path`) `/Users/emre/data/MNIST/raw/...` olarak sabit yazılıdır; bunları kendi kopyanıza yönlendirin.

**Kanıt dosyalarındaki yollar.** Dondurulmuş manifestler ve koşu kayıtları, özgün makinenin mutlak yollarını ve yorumlayıcısını içerir. Kanıt oldukları için değiştirilmeden bırakıldılar. `mts/config.py` dosyasını düzenlemek yapılandırma özetini değiştirir; bu yüzden kendi makinenizdeki bir koşu yeni bir çalışmadır, yeni bir dondurma ve yeni çıktı yolları gerektirir. Özgün manifeste karşı doğrulanamaz.

Depo kökünden, kendi Python'unuzla:

```bash
python -m unittest discover -s tests -t tests -v
```

```bash
python -m mts technical --out technical_outputs/my_check
```

```bash
python -m mts freeze --manifest freeze/MY_MANIFEST.json --output-dir results/my_run
```

```bash
python -m mts scientific --manifest freeze/MY_MANIFEST.json --i-am-the-coordinator
```

```bash
python -m mts analyze --run-dir results/my_run
```

`tests/test_data.py` içindeki veri testleri gerçek MNIST eğitim dosyalarını okur. MPS yoksa MPS testleri atlanır ve bunu açıkça belirtir.

**Yeniden eğitmeden raporlanan sayıları yeniden hesaplamak.** Depo, 18 bilimsel koşunun kaydedilmiş model çıktılarını içerir:

- `results/scientific_v1/pilot/*.npz`: pilot tahminleri ve logitleri, 12,2 MiB;
- `results/scientific_v1/runs/*/val_outputs.npz`: doğrulama çıktıları, 6,1 MiB.

Her dosyada orijinal kimlikleri, etiketler, kapı/uzman/sınıf/dönüş logitleri ve FP32 cihaz tahminleri bulunur. Görüntü veya model ağırlığı yoktur. `freeze_manifest.json`, `campaign_status.json` ve koşu başına `epochs.csv` ile birlikte bunlar, `mts/analysis.py` dosyasının okuduğu girdilerin tamamıdır. Böylece doğruluklar, bootstrap aralıkları ve karar, MNIST olmadan ve eğitim yapmadan yeniden hesaplanabilir. Analizci var olan bir `analysis/` klasörünün üzerine yazmayı reddeder; bu yüzden bir kopya üzerinde çalışın:

```bash
rsync -a --exclude analysis results/scientific_v1/ /tmp/mts_recheck/ && python -m mts analyze --run-dir /tmp/mts_recheck
```

Ardından `/tmp/mts_recheck/analysis/` ile `results/scientific_v1/analysis/` klasörlerini karşılaştırın. Bu yeniden hesaplama, yayın kopyası hazırlanırken çalıştırılmadı.

**Depoda olmayanlar.** Eğitilmiş model ağırlıkları (`final.pt`, koşu başına yaklaşık 2 MB), teknik koşuların kontrol noktaları ve tahmin dizileri ile MNIST verisi bu depoda yoktur. Yeniden eğitim için, yukarıda anlatıldığı gibi kendi MNIST kopyanız ve yeni bir dondurma gerekir.

## Kaynaklar

Aşağıdakiler projenin kendisinin kontrol ettiği kaynaklardır. 27 kaynağın tamamı ve her birinin okunma derinliği için bkz. [literature_review_2026_11_01/SOURCE_LEDGER.txt](literature_review_2026_11_01/SOURCE_LEDGER.txt).

- Kaba vd., *Equivariance with Learned Canonicalization Functions*, ICML 2023. https://proceedings.mlr.press/v202/kaba23a.html
- Kim vd., *Learning Probabilistic Symmetrization for Architecture Agnostic Equivariance*, 2023. https://arxiv.org/abs/2306.02866
- Dym, Lawrence, Siegel, *Equivariant Frames and the Impossibility of Continuous Canonicalization*, ICML 2024. https://proceedings.mlr.press/v235/dym24a.html
- Kasela vd., *DESIRE-ME*, ECIR 2024. https://arxiv.org/abs/2403.13468
- Jeon vd., *Soft Task-Aware Routing of Experts for Equivariant Representation Learning (STAR)*, NeurIPS 2025. https://proceedings.nips.cc/paper_files/paper/2025/hash/1074541383db5ef12d6ac66d2f8e8d34-Abstract-Conference.html
- Feng, Xu, Tao, *Self-Supervised Representation Learning by Rotation Feature Decoupling*, CVPR 2019. https://openaccess.thecvf.com/content_CVPR_2019/html/Feng_Self-Supervised_Representation_Learning_by_Rotation_Feature_Decoupling_CVPR_2019_paper.html
- Patrini vd., *Making Deep Neural Networks Robust to Label Noise: a Loss Correction Approach*, CVPR 2017. https://arxiv.org/abs/1609.03683
- Perez vd., *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI 2018. https://arxiv.org/abs/1709.07871

## Köken ve lisans

- **Kim ne yaptı:** projeyi depo sahibi yürüttü. Kod ve testler Claude Code (Opus 5.5 High) ile yazıldı. Tasarım eğitimden önce, sonuçlar da eğitimden sonra üç yapay zekâ modeliyle tartışıldı; bu süreç `reviews/` ve `PROTOCOL.txt` içinde kayıtlıdır.
- **Depoda olmayanlar:**
  - fikrin çıktığı yayımlanmamış taslak makale;
  - eski deney betikleri;
  - ham yapay zekâ sohbet dökümleri ve koordinasyon kayıtları; buna `literature_review_2026_11_01/DEBATE_RECORD.txt` de dahildir (`KARAR_TR.txt` ona atıf yapar ve `INTEGRITY.json` özetini içerir, ancak özel oturum bağlantıları içerdiği için eklenmedi);
  - özel oturum bağlantıları (iki inceleme özetinden çıkarıldı);
  - model ağırlıkları ve kontrol noktaları, teknik koşuların tahmin dizileri ve MNIST verisi. Bilimsel koşuların tahmin dizileri depoya eklenmiştir.
- **Lisans:** lisans dosyası eklenmemiştir. Aksi belirtilmedikçe tüm hakları depo sahibine aittir. Yeniden kullanmadan önce depo sahibiyle iletişime geçin.
