# Türk Yemeği Tanıma

Tabağın fotoğrafından 25 (genişletmeyle 34) Türk yemeğinden hangisi olduğunu söyleyen masaüstü uygulaması. Yapay Sinir Ağları dersi vize sonrası projesi.

**Kullanım:** "Tabağı kameraya tut (ya da internetten bir görseli yapıştır), yemeğin adını söylesin."

## Durum

| Parça | Durum |
|---|---|
| Veri indirme + kopya (sızıntı) temizliği | Hazır, gerçek veriyle çalıştırıldı |
| Eğitim (2 aşamalı transfer learning), 4 omurga seçeneği | Hazır; duman testi geçti |
| Metrikler (doğruluk, makro P/R/F1, MCC, top-3, ECE, bootstrap GA, McNemar) | Hazır |
| GUI (dosya, pano, URL, sürükle-bırak, kamera + canlı tahmin, Grad-CAM) | Hazır; kamera gerçek cihazda denenmeli |
| Önizleme koşusu (resnet18, 160 px, 5 epoch, CPU) | Bitti, aşağıda. **Nihai sonuç değil.** |
| Nihai eğitim koşuları (4 omurga, 3 tohum, ablasyonlar) | **Yapılmadı** (laptopta çalıştırılacak, bkz. CLAUDE.md "Yapılacaklar") |

### Önizleme sonucu (temizlenmiş test kümesi, 1113 görüntü)

resnet18, 160 px, 2 epoch kafa + 3 epoch ince ayar, tek tohum. Hiperparametre araması yok.

| Metrik | Değer |
|---|---|
| Doğruluk | 0,839 (%95 GA 0,818–0,860) |
| Makro-F1 | 0,832 (0,808–0,852) |
| MCC | 0,832 |
| Top-3 doğruluk | 0,944 |
| ECE | 0,127 |

En zayıf sınıflar (F1): Karnıyarık 0,64, İzmir Köfte 0,72, Et Sote 0,74. En iyi: Biber Dolması, Yaprak Sarma, Hamsi (0,91). Bu sayı küçük bir CPU koşusundan; omurga karşılaştırması, çoklu tohum ve ablasyonlar yapılmadan rapora konmamalı.

## Veri

TurkishFoods-25: 11.461 görüntü, 25 sınıf (Kayıkçı, Başol, Dörter, UBMK 2019). Veri bu depoda yok; `python tools/download_data.py` indirir. Lisans belirsiz (görüntüler web kaynaklı), yalnızca yerel akademik kullanım.

**Kopya temizliği.** Web'den toplanan veride aynı fotoğraf bölümler arasında olabilir. Ölçüm: train içinde 66 birebir kopya, test'in 10'u train'de birebir, yaklaşık %2,6'sı yakın-kopya (64 bit dHash, Hamming ≤ 4). Eval/test'ten çıkarıldı:

| Bölüm | Ham | Temiz |
|---|---|---|
| train | 9168 | 9099 |
| val | 1146 | 1115 |
| test | 1147 | 1113 |

Sınıflar dengesiz (en az 181, en çok 706 eğitim görüntüsü), bu yüzden sınıf ağırlıklı kayıp ve makro-F1 kullanılır.

## Yöntem

- **Model:** torchvision, ImageNet önceden eğitilmiş omurga (resnet18, resnet50, efficientnet_b0 varsayılan, mobilenet_v3_large); son katman 25 sınıfa göre yeniden kurulur. Hocanın "kendi yazmanız" şartı bu projede gevşetildi; karar ve gerekçe `logs/decisions.md`'de. Savunma için `--no-pretrained` ablasyonu var.
- **Eğitim:** Aşama 1 yalnız kafa, aşama 2 tüm ağ ince ayar (AdamW, kosinüs LR). Etiket yumuşatma 0,1. Erken durdurma doğrulama makro-F1 üzerinde.
- **Değerlendirme:** Test'e eğitim sonunda bir kez bakılır. Doğruluk, makro precision/recall/F1, MCC, top-3, ECE, karışıklık matrisi, bootstrap %95 GA, McNemar (iki model), çoklu tohum ortalama ± std.
- **Açıklanabilirlik:** Grad-CAM (Selvaraju ve ark., ICCV 2017, DOI: 10.1109/ICCV.2017.74).

## "Tanımıyorum" (açık-küme reddi) ve ölçümü

Softmax her görüntüye 25 sınıftan birini verir. Bunu önlemek için `python -m src.ood` bir "bu yemeklerden biri mi?" skoru (MSP, max-logit, enerji, Mahalanobis) karşılaştırır.
Kurallar: eşik **yalnız ID doğrulama** kümesinden (%90 kabul); skor türü OOD verisinin **yarısında** seçilir, sonuçlar **ayrı tutulan diğer yarıda** raporlanır.
OOD kümeleri: CIFAR-10, Tiny-ImageNet, Oxford-Flowers (yemek değil), Food-101 (Türk listesinde olmayan yemekler; baklava/dumpling/pilav benzerleri çıkarıldı).

`r18_160_preview` (önizleme modeli) sonucu — seçilen skor: enerji, held-out ortalama AUROC 0,87:

| Kabul oranı | ID test yanlış red | Reddedilen: CIFAR-10 | Tiny-ImgNet | Çiçek | Food-101* |
|---|---|---|---|---|---|
| %95 | %6 | %36 | %31 | %38 | %46 |
| **%90 (varsayılan)** | **%11** | **%68** | **%46** | **%55** | **%63** |
| %80 | %21 | %95 | %69 | %74 | %82 |
| %70 | %33 | %98 | %83 | %87 | %91 |

Dürüst yorum: ayrım var ama kusursuz değil; yemek-dışı görüntülerin yaklaşık yarısı varsayılan eşikte hâlâ kabul edilir. Zayıf önizleme modeli (160 px, 5 epoch) bunun bir nedenidir; son model ve `python -m src.ood <koşu>` yeniden çalıştırılmalıdır. Dış baklava (Food-101, 200 görüntü): top-1 %76,5, %81,5'i kabul edildi (web-kazıma testine göre düşüş: dağılım kayması).
*Food-101 = yakın-OOD (en zor).

## Model bir CNN mi?

Evet. Tüm omurga seçenekleri (resnet18/50, efficientnet_b0, mobilenet_v3_large) **evrişimli sinir ağıdır**; ImageNet ile önceden eğitilmiş, son katmanı 25 sınıfa göre yeniden kurulmuştur. resnet18 = 11,2 milyon parametre.

## Daha güçlü omurgalar ve Mac'te eğitim

Aday omurgalar (hepsi CNN, ImageNet ön eğitimli): resnet18 (11,2 M parametre), resnet50, efficientnet_b0, mobilenet_v3_large, **efficientnet_v2_s (20,2 M)**, **convnext_tiny (27,8 M)**.
Mac (Apple Silicon) için `train.py` GPU'yu otomatik seçer (CUDA yoksa MPS). Önerilen ortam:

```bash
pip install torch torchvision          # macOS tekerleği MPS destekli
export PYTORCH_ENABLE_MPS_FALLBACK=1   # MPS'te olmayan işlemler CPU'ya düşer
python -m src.train --run cnx_s42 --model convnext_tiny --img-size 224 --batch-size 32
```
Bellek yetmezse `--batch-size 16`. Süre/başarı iddiası yapılmadı: bu sandbox'ta MPS yok, Mac'te ölçülecek ve `logs/experiments.csv`'ye düşecek.

## Sınıf genişletme: 25 → 34 yemek (Adana Kebap, İskender, Döner, ...)

Kullanıcı isteğiyle 9 sınıf eklendi: Adana Kebap, İskender, Döner, Tantuni, Kokoreç, Menemen, Mercimek Çorbası, Kıymalı Pide, Sütlaç. Kaynak: Hugging Face `alpsahin/Turkish-Food-Dataset-v3` (lisans belirsiz, etiketler YOLO tespit verisinden). **İnegöl köfte ve yağlama hiçbir açık sette yok**; kendi fotoğrafınla eklenir (aşağıda).

```
python tools/download_new_classes.py        # ≈200 MB, data/raw_new/ üretir (+ report.json)
python -m src.train --run effb0_34_s42      # veri varsa otomatik 34 sınıf
python -m src.ood effb0_34_s42              # her yeni model için yeniden
python -m tools.review_kebap effb0_34_s42   # eski "Kebap" etiket çakışması (aşağıya bak)
```

Bilinmesi gereken üç dürüst nokta:

1. **Alan farkı (kestirme riski).** Yeni görüntüler 256×256 kare ve ~45 KB, TurkishFoods-25 görüntüleri ~260×185 ve ~10 KB. Düzeltilmezse model yemeği değil çözünürlüğü öğrenir. Betik her yeni görüntüyü orijinal boyut dağılımından seçilen bir boyuta ortadan kırpıp küçültür ve benzer JPEG baytına kodlar; ardından yalnız (genişlik, yükseklik, bayt) ile "yeni mi eski mi" tahmini yapan bir sınıflandırıcının dengeli doğruluğunu `data/raw_new/report.json`'a yazar (sandbox denemesinde 0,62; 0,5 ideal). Tamamen sıfır değil, raporda belirtilmeli.
2. **Set içi çoğaltma.** Adana Kebap'te 452 görüntünün 125'i (%28) birebir ya da yakın kopya çıktı; bunlar atılır. Eğitim sayıları ham sayıdan düşüktür.
3. **Eski "Kebap" sınıfı karışık** (Adana, şiş, döner dürüm görüldü). `tools/review_kebap.py` eğitimdeki şüpheli görüntüleri model tahminiyle işaretler, kontak sayfası üretir; `--apply` ile eğitimden çıkarır (ya da `--relabel`). Val/test'e dokunulmaz: o kümelerdeki gürültü Kebap sınıfının sonuçlarını bir miktar kötüleştirir ve raporda yazılmalıdır.

Yeni bir sınıf eklemek (örn. İnegöl Köfte): `src/config.py` içindeki `NEW_CLASSES`'e `{"name": "İnegöl Köfte", "hf": None}` ekle, fotoğrafları `data/own/İnegöl Köfte/` içine koy (sınıf başına ≥150 temiz görüntü), betiği yeniden çalıştır. Eski 25 sınıflı koşular (`cnx_s42` gibi) çalışmaya devam eder; yeni veriyle kıyaslamak için yeniden eğit.

## Veri zenginleştirme (kendi fotoğrafların)

Telefonla çektiğin fotoğrafları `data/extra/<Sınıf Adı>/` içine koy (ör. `data/extra/Mantı/1.jpg`) ve `--extra-dir data/extra` ile eğit.
`src/extra.py` sızıntıyı engeller: eğitimde olanlar (MD5), doğrulama/test'e neredeyse aynı olanlar (dHash ≤ 4) ve kendi içindeki kopyalar atılır; **yalnızca eğitime** eklenir, val/test değişmez (eski-yeni sonuçlar karşılaştırılabilir).
Ayrı bir "telefon fotoğrafı" test kümesi tutmak, web-kazıma testinin iyimserliğini ölçmenin en dürüst yoludur.

## Çalıştırma

```
pip install -r requirements.txt
python tools/download_data.py
python -m src.train --run effb0_s42
python -m app.desktop_app --run effb0_s42
```

## Kayıt (log)

`logs/decisions.md` (karar + gerekçe + elenen alternatif), `logs/experiments.csv` (her koşu otomatik), `logs/dev_log.md` (serbest notlar). GUI'deki "Günlük" sekmesinden de okunur ve not eklenir.

## Kaynaklar

- Kayıkçı Ş., Başol Y., Dörter E. (2019). Classification of Turkish cuisine with deep learning on mobile platform. UBMK 2019. DOI: doğrulanamadı (IEEE Xplore'dan kontrol edin).
- Güngör C., Baltacı F., Erdem A., Erdem E. (2017). Turkish cuisine: a benchmark dataset with Turkish meals for food recognition. SIU 2017. DOI: 10.1109/siu.2017.7960494
- Alp S. (2024). Transfer learning for Turkish cuisine classification. BSJ Eng Sci 7(6):1302–1309. DOI: 10.34248/bsengineering.1540980
- He K. ve ark. (2016). Deep residual learning for image recognition. CVPR. DOI: 10.1109/CVPR.2016.90
- Tan M., Le Q. (2019). EfficientNet. ICML. arXiv:1905.11946 (DOI: 10.48550/arXiv.1905.11946)
