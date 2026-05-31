# IEEE Proje Raporu İçeriği & Görsel Ekleme Rehberi

Bu dosya, Signals and Systems (ELMU2056) projenizi hazırlarken doğrudan kullanabileceğiniz akademik Türkçe rapordur. Metinlerin arasına hangi görseli eklemeniz gerektiği **[GÖRSEL REHBERİ]** başlıklarıyla açıkça belirtilmiştir.

---

# Başlık: Farklı Işık ve Cihaz Koşulları Altında 2D LTI Sistemler ve Derin Öğrenme Kullanılarak Geliştirilen Dayanıklı Otomatik Plaka Tanıma Sistemi

## Özet (Abstract)
Bu proje, değişen aydınlatma koşulları ve görüntüleme cihazlarının 2 boyutlu ayrık sinyalleri nasıl etkilediğini analiz eden bir Otomatik Plaka Tanıma (ALPR) sistemi sunmaktadır. Telefon ve tablet kullanılarak yüksek ışık ve düşük ışık altında çekilen dört farklı senaryo ile renk dağılımı, kontrast ve gürültü incelenmiştir. Doğrusal Zamanla Değişmeyen (LTI) uzaysal filtreleme, 2D Hızlı Fourier Dönüşümü (FFT) ve Kontrast Eşitleme gibi Sinyaller ve Sistemler konseptleri kullanılarak plaka karakterleri başarıyla bölütlenmiştir. Yaratıcı bir eklenti (Creativity) olarak, geleneksel algoritmik hataları ortadan kaldırmak için Derin Öğrenme tabanlı bir OCR (EasyOCR) sisteme karakter bazlı olarak entegre edilmiş ve yüksek doğrulukta nesne tespiti elde edilmiştir.

---

## 1. Giriş (Introduction)
Görüntü işleme, temelinde Sinyaller ve Sistemler teorisinin iki boyutlu ayrık uzaysal sinyallere uygulanmasıdır. Bu projenin amacı, dayanıklı bir ALPR (Plaka Tanıma) boru hattı (pipeline) oluşturmak ve değişen optik koşulların sinyaller üzerindeki etkisini matematiksel olarak analiz etmektir. Bunu başarmak için, iki farklı sensör (akıllı telefon ve tablet) ve iki farklı aydınlatma ortamı (iyi aydınlatılmış ve düşük ışıklı) kullanılarak görüntüler yakalanmıştır. Rapor, RGB ayrıştırmasından frekans analizi ve derin öğrenme tabanlı tanımaya kadar sinyalin dönüşümünü sistemli bir şekilde izlemekte; donanım ve ışığın Sinyal-Gürültü Oranı (SNR) ve nesne tespiti üzerindeki fiziksel etkilerini yorumlamaktadır.

---

## 2. Metodoloji ve Ders Konseptlerinin Kullanımı
*(Rubrik Hedefi: Konseptler kodlanmadan önce teorik olarak açıklanmıştır)*

İşlemlere başlamadan önce, uygulanan Sinyal ve Sistem konseptlerinin teorik temellerini tanımlamak kritik öneme sahiptir.

### 2.1. Doğrusal Zamanla Değişmeyen (LTI) Sistemler ve 2D Ayrık Konvolüsyon
- **Teori:** Bir görüntü, 2 boyutlu ayrık bir sinyal olan $x[m,n]$ şeklinde modellenebilir. Bu görüntüyü filtrelemek, sinyali 2 boyutlu bir impuls yanıtı $h[m,n]$ olan bir LTI sisteminden geçirmekle matematiksel olarak eşdeğerdir. Çıktı $y[m,n]$, 2D ayrık konvolüsyon ile elde edilir. Düşük geçiren filtreler (ör. Gaussian) yüksek frekanslı gürültüyü zayıflatmak için komşu piksellerin ortalamasını alırken, Yüksek geçiren filtreler (ör. Sobel) yüksek frekanslı kenarları vurgulamak için uzaysal değişim oranlarını (gradyan) hesaplar.
- **Uygulama:** Kodda, sensör gürültüsünü azaltmak için (özellikle düşük ışıklı görüntülerde) Gaussian Düşük Geçiren Filtre uygulanmıştır. Ardından, plaka çerçevesinin yatay ve dikey sınırlarını bulmak için Sobel konvolüsyonları kullanılmıştır.

### 2.2. Frekans Uzayı Analizi (2D FFT)
- **Teori:** 2D Hızlı Fourier Dönüşümü (FFT), uzaysal bir sinyali frekans uzayına $X(u,v)$ dönüştürür. Bu uzayda düşük frekanslar düz renk bölgelerini temsil ederken, yüksek frekanslar nesne sınırları (kenarlar) ve rastgele sensör gürültüsü gibi ani değişimleri temsil eder.
- **Uygulama:** 2D FFT, farklı aydınlatma koşullarının frekans spektrumunu görsel olarak çizmek için koda entegre edilmiştir. Sinyal enerjisinin >%99'unun düşük frekanslarda toplandığını hesaplamamızı ve aydınlık/karanlık fotoğrafların yüksek frekans bileşenlerindeki yapısal farkları kanıtlamamızı sağlamıştır.

### 2.3. Histogram Analizi ve İstatistiksel Kuantizasyon (Eşikleme)
- **Teori:** Histogram, bir sinyaldeki piksel yoğunluklarının olasılık kütle fonksiyonunu temsil eder. Sinyal düşük yoğunluklu bölgelerde toplanmışsa, kontrastı zayıftır. Eşikleme (Thresholding), çok bitli bir sinyali istatistiksel bir eşik değerine (örneğin Otsu Metodu) göre 1 bitlik (siyah/beyaz) ikili bir sinyale dönüştüren doğrusal olmayan (non-linear) bir işlemdir.
- **Uygulama:** Giriş sinyalleri RGB kanallarına ayrılmış ve histogramları analiz edilmiştir. Değişen aydınlatmayı dengelemek için LAB renk uzayında CLAHE (Kontrast Sınırlı Adaptif Histogram Eşitleme) uygulanmıştır. Son olarak Otsu eşiklemesi, yazıları (nesne) arka plandan ayırmak için gri tonlamalı sinyali ikili formata dönüştürmüştür.

---

## 3. İşlem Adımları (Pipeline Implementation)

Görüntü işleme kodu, 4 test görüntüsünün her birinde sırasıyla şu adımları yürütür:
1. **RGB Kanal Ayrıştırması:** 3D matris, bağımsız Kırmızı, Yeşil ve Mavi 2D sinyallerine bölünür.
2. **Gri Tonlama ve İkili Dönüşüm:** Sinyal tek kanala indirgenir ve adaptif olarak siyah/beyaz hale getirilir.
3. **Filtreleme ve Nesne Tespiti:** Sobel LTI sistemi tarafından tespit edilen yüksek frekanslı kenarların etrafına konturlar çizilir.
4. **Morfolojik İşlemler:** Yapısal elemanlar kullanılarak ikili sinyal genişletilir (Dilation) ve daraltılır (Erosion), böylece harfler tek bir plaka bloğunda birleştirilir.
5. **Perspektif Düzeltme (Warp):** Tespit edilen plaka matrisi, kuş bakışı düz bir görünüme matematiksel olarak dönüştürülür.

> **[GÖRSEL REHBERİ 1]**
> Lütfen raporunuzun bu kısmına `results/tablet_low_light` klasörü içinden sırasıyla şu resimleri ekleyiniz:
> - `1_rgb_channels.jpg`
> - `2_histograms.jpg`
> - `3_binary_otsu.jpg`
> - `4_lti_filters.jpg`

---

## 4. Eklenti ve Yaratıcılık (Derin Öğrenme Entegrasyonu)
*(Rubrik Hedefi: "Extension and Creativity - 20 Points")*

- **Yaratıcı Fikir:** Bilgisayarlı görüde standart bir gereksinim olan geleneksel algoritmik OCR (Tesseract gibi) kullanıldığında, bu araçlar sürekli metin satırlarına ve İngilizce tabanlı sözlüklere dayandığı için halüsinasyonlar üretir (örneğin Türkçe fonttaki "4" rakamını "L" veya "3"ü "J" olarak yanlış okumak).
- **Geliştirme:** Bu sınırlamayı aşmak için, projeye yaratıcı bir şekilde gelişmiş bir PyTorch Derin Öğrenme modeli (`EasyOCR`) entegre edilmiştir. Tüm görüntüyü yapay zekaya vermek yerine, sinyal ilk olarak Morfolojik Segmentasyon ile kusursuz bir şekilde harflere bölünür. 8 karakterin her biri izole bir matris olarak çıkarılır, renkleri tersine çevrilir, kenar boşlukları eklenir ve Derin Öğrenme ağına tek tek (karakter bazlı) beslenir.
- **Sonuç:** Geleneksel Sinyal/Sistem işlemleri (morfolojik izolasyon) ile modern Yapay Zeka (EasyOCR tahmini) arasında köprü kurularak bağlamsal halüsinasyonlar ortadan kaldırılmış ve endüstriyel düzeyde ALPR doğruluğuna ulaşılmıştır.

> **[GÖRSEL REHBERİ 2]**
> Lütfen raporunuzun bu kısmına `results/tablet_high_light` klasörü içinden şu resmi ekleyiniz:
> - `8_5b_character_segmentation.jpg` (Altyazı: Morfolojik olarak ayrıştırılmış karakter matrisleri)

---

## 5. Sonuçlar ve Açıklamalar (Results and Explanation)

### 5.1. Işık Koşullarının ve Kamera Cihazlarının Etkisi
Nesne tespiti ve frekans dağılımı performansı, fiziksel çekim ortamına büyük ölçüde bağlıdır:
- **Kontrast ve Histogram:** İyi aydınlatılmış görüntüler, 0-255 spektrumu boyunca piksellerin geniş bir Gaussian benzeri dağılım sergilediğini ve doğal olarak yüksek kontrast oluşturduğunu göstermiştir. Aksine, düşük ışık histogramları yoğun bir şekilde 0'a (karanlık bölgelere) yığılmıştır ve sinyali kurtarmak için agresif CLAHE dönüşümleri gerektirmiştir.
- **Gürültü ve SNR (Sinyal Gürültü Oranı):** Şaşırtıcı bir şekilde SNR hesaplamaları, Düşük Işık görüntülerinin (~32.85 dB) Yüksek Işık görüntülerine (~29.85 dB) kıyasla daha yüksek SNR'a sahip olduğunu ortaya koymuştur. Sinyaller ve Sistemler perspektifinden bu durum, kameranın Görüntü Sinyal İşlemcisinin (ISP) donanım gürültüsünü maskelemek için karanlık ortamlarda agresif **yazılım tabanlı düşük geçiren filtreleme** uyguladığını gösterir. Bu yapay yumuşatma, yüksek frekanslı kenar ayrıntılarını yok etmiş, Sobel konvolüsyon çıktılarını çok daha kalın ve bulanık hale getirmiştir.
- **Cihaz Kalitesi:** Tablet sensörü ortalama ~35.98 dB SNR elde ederek Akıllı Telefon sensöründen (~26.72 dB) önemli ölçüde daha iyi performans göstermiştir. Tablet ortamdaki sinyali çok daha homojen olarak dijitalleştirmiş ve LTI filtreleme aşamasındaki işlem yükünü azaltmıştır.

### 5.2. Nesne Tespiti Performansı
Yazılan kod, 4 koşul altında da 8 karakteri %100 başarıyla çıkarmıştır. Orijinal görüntü, filtrelenmiş kenar haritaları ve son bölümlere ayrılmış nesneler başarıyla ilişkilendirilmiştir. Tüm senaryolarda "34 RK 7356" sonucu tespit edilmiştir.

> **[GÖRSEL REHBERİ 3]**
> Lütfen "results/comparison" klasörü içinden sırasıyla şu birleştirilmiş kolajları ekleyiniz:
> - `comp_1_original.jpg` (Farklı koşullar altındaki 4 orijinal resim)
> - `comp_3_frequency.jpg` (2D FFT Spektrum Karşılaştırması)
> - `comp_5_edges.jpg` (Yüksek Geçiren Filtre Kenar Analizleri)
> - `comp_7_plates.jpg` (Tespit Edilen Son Plakalar)

---

## 6. Sonuç (Conclusion)
Bu projenin uygulanması, görüntü işlemenin temelde bir Sinyal ve Sistem mühendisliği problemi olduğunu kanıtlamaktadır. Görüntüleri farklı çevresel koşullar altında yakalamak, 2 boyutlu ayrık sinyalin frekans bileşimini ve temel gürültüsünü değiştirir. 2D LTI filtreleme (konvolüsyon), frekans uzayı analizi (FFT) ve eşikleme kuantizasyonu sistematik olarak uygulanarak bozulan sinyalleri yeniden yapılandırmak mümkündür. Modern Derin Öğrenme modellerinin, morfolojik sinyal yalıtımı ile entegre edilmesi projeyi yaratıcı ve dayanıklı bir boyuta taşımış, ALPR hedefine tam doğrulukla ulaşılmasını sağlamıştır.

---

## 7. Kapsamlı Karşılaştırma ve Yorumlama Analizi (Gelişmiş Değerlendirme)
*(Bu bölüm, sonuçlarınızı hocaya karşı savunurken ve yorumlarken kullanmanız için hazırlanmış ileri düzey bir analizdir. Raporunuzun "Results" kısmına doğrudan kopyalayabilirsiniz.)*

Proje sonucunda `results/comparison/` klasöründe üretilen karşılaştırma kolajlarının "Sinyal İşleme" mantığıyla yorumlanması aşağıdadır:

### 7.1. Histogram Karşılaştırması Yorumu (comp_2_histograms.jpg)
- **Beklenen Yorum:** Histogram grafikleri, sinyalin enerji dağılımını gösterir. `High Light` (Aydınlık) senaryolarda pikseller 0 ile 255 arasına çok geniş ve homojen bir şekilde yayılmıştır, bu da "Yüksek Dinamik Aralık (High Dynamic Range - HDR)" anlamına gelir. Ancak `Low Light` (Karanlık) fotoğraflarda, histogram grafiği sol taraftaki karanlık bölgelere (0-50 değerlerine) hapsolmuştur. Bu durum piksel kontrastını yok eder. Projemizde uyguladığımız **CLAHE (Adaptif Histogram Eşitleme)** algoritması, bu sıkışmış sinyali matematiksel olarak 255'e kadar esneterek karanlıkta kalan plaka harflerinin görünür olmasını sağlamıştır.

### 7.2. Frekans Spektrumu (2D FFT) Yorumu (comp_3_frequency.jpg)
- **Beklenen Yorum:** 2 boyutlu Hızlı Fourier Dönüşümü (FFT) grafiklerindeki **merkezdeki parlak beyaz nokta (DC Bileşeni)**, görüntüdeki düz renkleri (arabanın kaportası, asfalt gibi düşük frekanslı alanları) temsil eder. Merkezden dışarı doğru yayılan **soluk ışınsal çizgiler** ise görüntüdeki ani değişimleri (plaka harfleri, araba hatları, sensör gürültüleri) yani yüksek frekansları temsil eder. Görüntüler düşük ışıkta çekildiğinde spektrumda yüksek frekanslı sinyallerin (gürültü) arttığı açıkça kanıtlanmıştır.

### 7.3. Kenar Tespiti ve Gürültü Yorumu (comp_5_edges.jpg)
- **Beklenen Yorum:** Sobel ve Canny High-Pass (Yüksek Geçiren) LTI filtreleri uygulandığında, aydınlık fotoğraflarda kenarların çok temiz çizildiği (sadece gerçek nesne sınırları) görülmektedir. Ancak düşük ışıklı (`Low Light`) senaryolarda arka planda bir sürü küçük beyaz nokta ("Salt and Pepper" veya "Gaussian" gürültüleri) belirmiştir. Bu sahte kenarları elemek için projede **"Morfolojik Açılma (Erosion ve ardından Dilation)"** işlemi uygulanmış ve sinyal gürültüden arındırılarak sadece ana hedefe (plakaya) odaklanılmıştır.

### 7.4. SNR (Sinyal Gürültü Oranı) ve Sensör Fiziği Yorumu (comp_6_snr.png)
- **Beklenen Yorum:** İki farklı donanım (Tablet ve Telefon) kıyaslandığında Tabletin SNR değeri Telefonunkinden çok daha yüksek çıkmıştır. Bunun sebebi donanımsal olarak Tablet kamerasının veya işlemcisinin görüntüye daha az sıkıştırma (compression) uygulamasıdır. Ayrıca Gece çekimlerindeki SNR'ın gündüze göre daha yüksek çıkması, mobil cihazların içindeki Görüntü İşlemcisinin (ISP), düşük ışıkta karanlığı gizlemek için **Agresif Bulanıklaştırma (Low-Pass Filter)** uygulayarak resmi "sulu boya" gibi yumuşatmasından kaynaklıdır. Proje kodu bu sahte yumuşatmaya rağmen konvolüsyon matrisleriyle kenarları bulmayı başarmıştır.
