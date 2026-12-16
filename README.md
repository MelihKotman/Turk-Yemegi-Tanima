# Türk Yemeği Tanıma

Bir tabak fotoğrafına bakıp **34 Türk yemeğinden** hangisi olduğunu söyleyen masaüstü uygulaması. Model, PyTorch ile **sıfırdan yazılmış sade bir CNN** (önceden eğitilmiş ağırlık yok, 2,36 milyon parametre). Bolu Abant İzzet Baysal Üniversitesi, Yapay Sinir Ağları dersi vize sonrası projesi.

Fotoğrafı dosyadan, panodan, internet adresinden (URL), sürükle-bırakla ya da laptop kamerasından verebilirsin. Uygulama en olası yemeği, güven yüzdesini ve ilk üç tahmini gösterir; güven düşükse "Tanımıyorum" der.

![Tanı ekranı](docs/arayuz_tani.png)

| Sonuçlar sekmesi | "Model nasıl çalışıyor" sekmesi |
|---|---|
| ![Sonuçlar](docs/arayuz_sonuc.png) | ![Model nasıl çalışıyor](docs/arayuz_nasil.png) |

## Sonuçlar (test kümesi, 1 557 fotoğraf)

Model `cnn_s42` (tek tohum, 40 epoch, en iyi epoch 38). Test kümesine yalnızca eğitim bittikten sonra bir kez bakıldı; epoch seçimi doğrulama kümesine göre yapıldı.

| Metrik | Değer | %95 güven aralığı (bootstrap) |
|---|---|---|
| Doğruluk | 0,753 | 0,732 – 0,774 |
| Makro-F1 | 0,752 | 0,728 – 0,771 |
| MCC | 0,745 | |
| İlk 3 doğruluğu | 0,910 | |
| ECE (güven kalibrasyonu, düşük iyi) | 0,077 | |

Rastgele tahmin 34 sınıfta yaklaşık %2,9'dur.

- **En zayıf sınıflar (F1):** Kebap 0,56, Döner 0,59, Karnıyarık 0,62, Kokoreç 0,62, Tantuni 0,62.
- **En çok karışan çiftler (gerçek → tahmin):** Tantuni → Kokoreç (10), Döner → İskender (9), Kebap → İzmir Köfte (6), Kebap → Adana Kebap (5), Sütlaç → Mercimek Çorbası (5).
- **Aşırı öğrenme:** son epoch'ta eğitim doğruluğu 0,836, doğrulama 0,769. Doğrulama eğrisi 40. epoch'ta hâlâ yavaş yükseliyor.

### Dürüst notlar

- **Tek tohum.** Tüm sayılar tek bir eğitimden gelir. Güven aralığı yalnızca test örneklemesinin belirsizliğini gösterir, eğitimin rastgeleliğini göstermez.
- **Ablasyon yapılmadı** (görüntü boyutu, sınıf ağırlığı, etiket yumuşatma ayrı ayrı denenmedi). Çoklu tohum ve McNemar testi planlandı, çalıştırılmadı.
- **Karşılaştırma:** aynı 34 sınıfla önceden eğitilmiş ConvNeXt-Tiny ince ayarıyla test doğruluğu 0,892 (makro-F1 0,892). Ders "modeli sıfırdan kuracaksınız" dediği için ana model sade CNN'dir; fark `logs/experiments.csv`'de kayıtlıdır.
- **"Tanımıyorum" süzgeci kusurlu.** En yüksek softmax olasılığına eşik konur (0,291). Gerçek test fotoğraflarının %10,7'sini yanlışlıkla reddeder; yabancı görüntülerden Food-101'in %46'sını, çiçek fotoğraflarının %44'ünü reddeder. Yani yabancı görüntülerin yarısından fazlası geçer.
- **Web kaynaklı veri.** Kalabalık ya da çok yemekli tabaklar modelin gördüğü dağılımın dışındadır. Harici 200 baklava fotoğrafında ilk tahmin doğruluğu %66,5 çıktı (test setinde %75).
- **Kebap sınıfında etiket gürültüsü** olabilir; etiketler tek tek incelenmedi.

## Ne kullandık?

| Alan | Araç |
|---|---|
| Dil | Python 3 |
| Derin öğrenme | **PyTorch**, **torchvision** (model sıfırdan, torchvision yalnızca dönüşümler ve yardımcılar için) |
| Arayüz | **PySide6** (Qt for Python): çerçevesiz pencere, çini motifli tasarım, kamera ve canlı tahmin |
| Veri işleme | NumPy, pandas, PyArrow (parquet), Pillow |
| Ölçüm ve istatistik | scikit-learn (metrikler), SciPy, bootstrap güven aralığı, McNemar testi, ECE |
| Grafikler | Matplotlib (karışıklık matrisi ve eğriler) |
| Veri indirme | Hugging Face Hub (`huggingface_hub`) |
| Hızlandırma | Apple Silicon'da MPS, yoksa CPU |
| Kayıt | Kendi günlük modülü (`src/log.py`): karar günlüğü, deney tablosu, serbest notlar |

Yazı tipleri (DM Serif Display, Lato) `app/fonts/` içinde, kendi lisanslarıyla gelir.

## Model

Sade bir evrişimli ağ: 5 blok, her blokta `[Conv3×3 → BatchNorm → ReLU] × 2` ve (5. blok hariç) MaxPool. Kanal sayıları 32-64-128-256-256. Sonra global ortalama havuzlama (GAP), Dropout 0,3, 34 çıkışlı Dense katman ve softmax. Giriş 160×160×3.

- **Parametre:** 2 362 626
- **Eğitim:** AdamW (öğrenme oranı 0,002, kosinüs çizelgesi, ağırlık çürümesi 1e-4), grup boyutu 64, 40 epoch, etiket yumuşatma 0,1, sınıf ağırlıklı kayıp, erken durdurma (sabır 8). Apple GPU'sunda yaklaşık 82 dakika.
- **Neden böyle?** Her seçimin gerekçesi ve elenen alternatifi `logs/decisions.md` içinde.

## Veri

34 sınıf, iki kaynaktan:

- **25 sınıf:** TurkishFoods-25 (Kayıkçı, Başol, Dörter, UBMK 2019): Aşure, Baklava, Biber Dolması, Börek, Çiğ Köfte, Enginar, Et Sote, Gözleme, Hamsi, Hünkâr Beğendi, İçli Köfte, Ispanak, İzmir Köfte, Karnıyarık, Kebap, Kısır, Kuru Fasulye, Lahmacun, Lokum, Mantı, Mücver, Pirinç Pilavı, Simit, Taze Fasulye, Yaprak Sarma.
- **9 sınıf eklendi:** Adana Kebap, İskender, Döner, Tantuni, Kokoreç, Menemen, Mercimek Çorbası, Kıymalı Pide, Sütlaç. Kaynak: Hugging Face `alpsahin/Turkish-Food-Dataset-v3`.

**Kopya temizliği.** Web'den toplanan veride aynı fotoğraf bölümler arasında bulunabilir ve test sonucunu şişirir. MD5 (birebir) ve 64 bit dHash (Hamming ≤ 4, neredeyse aynı) ile temizlendi. Eşik sezgiseldir. Sonuç: eğitim 11 208, doğrulama 1 562, test 1 557 görüntü (toplam 14 327).

**Alan farkı (kestirme riski).** Eski ve yeni sınıfların görüntüleri farklı boyut ve JPEG sıkıştırmasında geldiği için model yemek yerine çözünürlüğü öğrenebilirdi. Görüntüler ortadan kırpılıp yeniden boyutlandırılır ve JPEG kalite 75 ile yeniden kodlanır. Bu riski tamamen sıfırlamaz.

> **Veri bu depoda yok.** Lisansı belirsiz (görüntüler web kaynaklı); yalnızca yerel akademik kullanım içindir ve atıf zorunludur. Eğitilmiş ağırlık dosyaları (`*.pt`) da depoya konmadı; modeli kendin eğitebilirsin (aşağıda).

## Kurulum ve çalıştırma

```bash
git clone https://github.com/MelihKotman/Turk-Yemegi-Tanima.git
cd Turk-Yemegi-Tanima
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python tools/download_data.py            # TurkishFoods-25 (25 sınıf)
python tools/download_new_classes.py     # +9 sınıf (yaklaşık 200 MB)
python tools/download_ood.py             # "Tanımıyorum" kalibrasyonu için yabancı görüntüler

python -m src.train --run cnn_s42 --model simple_cnn   # sade CNN, ~80 dk (Apple GPU)
python -m src.ood cnn_s42                              # "Tanımıyorum" eşiği
python -m app.desktop_app --run cnn_s42                # uygulama
```

Diğer komutlar:

```bash
python -m src.train --run cnx34_s42 --model convnext_tiny   # hazır ağırlıklı karşılaştırma
python -m src.compare summary cnn_s1 cnn_s2 cnn_s3          # çoklu tohum özeti
python -m src.compare mcnemar cnn_s42 cnx34_s42             # iki modelin McNemar testi
python -m tools.make_screenshots cnn_s42                    # README ekran görüntüleri
```

Bayrakların tam listesi: `python -m src.train --help`.

## Dizin

```
app/        PySide6 arayüzü (Tanı, Model nasıl çalışıyor, Sonuçlar, Günlük)
src/        config, veri (kopya temizliği), model, eğitim, değerlendirme, OOD, Grad-CAM, çıkarım
tools/      veri indirme, etiket inceleme, ekran görüntüsü
artifacts/  koşu çıktıları: metrics.json, history.csv, karışıklık matrisi, test tahminleri (ağırlıklar hariç)
logs/       decisions.md (karar günlüğü), experiments.csv (deney tablosu), dev_log.md (notlar)
docs/       README görselleri
```

## Kayıt (log) ve tekrarlanabilirlik

Her anlamlı karar `logs/decisions.md` dosyasına (karar, gerekçe, elenen alternatif), her koşu `logs/experiments.csv` dosyasına otomatik, serbest notlar `logs/dev_log.md` dosyasına yazılır. Uygulamadaki "Günlük" sekmesi bunları okur ve not eklemene izin verir. Rapor ve makale yazarken buradan derlenir.

## Yapılabilecekler

1. Üç tohumla tekrar (ortalama ± standart sapma).
2. Ablasyonlar: görüntü boyutu 160 / 224 / 288, sınıf ağırlığı, etiket yumuşatma.
3. Veri artırma ve daha uzun eğitim.
4. Zayıf sınıflarda (Kebap, Döner, Tantuni) etiket incelemesi.
5. Grad-CAM ile hata analizi.
6. Artık bağlantılı (ResNet tarzı) bloklarla daha derin ama yine sıfırdan bir ağ.
7. Daha iyi "Tanımıyorum": ayrı bir "yemek değil" sınıfı.

## Kaynaklar

- Kayıkçı Ş., Başol Y., Dörter E. (2019). Classification of Turkish cuisine with deep learning on mobile platform. UBMK 2019. DOI: 10.1109/UBMK.2019.8906992
- Simonyan K., Zisserman A. (2015). Very deep convolutional networks for large-scale image recognition. DOI: 10.48550/arXiv.1409.1556
- Ioffe S., Szegedy C. (2015). Batch normalization. DOI: 10.48550/arXiv.1502.03167
- Lin M., Chen Q., Yan S. (2014). Network in network (global ortalama havuzlama). DOI: 10.48550/arXiv.1312.4400
- Loshchilov I., Hutter F. (2019). Decoupled weight decay regularization (AdamW). DOI: 10.48550/arXiv.1711.05101
- Szegedy C. ve ark. (2016). Rethinking the Inception architecture for computer vision (etiket yumuşatma). CVPR. DOI: 10.1109/CVPR.2016.308
- Selvaraju R. ve ark. (2017). Grad-CAM. ICCV. DOI: 10.1109/ICCV.2017.74

## Yazar

Melih Yiğit Kotman, Bilgisayar Mühendisliği, Bolu Abant İzzet Baysal Üniversitesi.
