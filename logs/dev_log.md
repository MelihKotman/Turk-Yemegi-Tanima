# Geliştirme günlüğü

Serbest notlar: ne yapıldı, ne bozuldu, ne öğrenildi. (GUI'deki "Günlük" sekmesi de buraya ekler.)

- 2026-12-03 — Veri indirildi (data/raw, 3 parquet). Sınıf dağılımı: en az Lahmacun (185 eğitim), en çok Kebap (706). Görüntü medyan boyutu ≈ 260×194, yani 224 piksel girişte hafif büyütme gerekir.
- 2026-12-03 — Kopya ölçümü: train içi 66 birebir kopya; test∩train birebir 10; eval∩train birebir 11; ~%2,6 yakın-kopya (dHash ≤ 4). Temizlik sonrası: train 9099, val 1115, test 1113.
- 2026-12-03 — Sandbox: torch 2.14.1+cpu ile torchvision CPU derlemesi uyumsuzdu (`operator torchvision::nms does not exist`); `torchvision==0.29.*+cpu` yeniden kurulunca düzeldi. Kendi bilgisayarında tek komutla: `pip install -r requirements.txt`.
- 2026-12-03 — Duman testi (resnet18, 480 görüntü, 128 px, 2 epoch): boru hattı uçtan uca çalıştı. Doğruluğu anlamsız, yalnızca kod yolunu doğrular.
- 2026-12-03 — Önizleme koşusu (r18_160_preview, sandbox CPU, ~24 dk): test doğruluk 0,839, makro-F1 0,832, MCC 0,832, top-3 0,944, ECE 0,127. Doğrulama doğruluğu ince ayarda 0,65 → 0,86 çıktı (hâlâ yükseliyordu, epoch artırılabilir). Zayıf sınıflar: Karnıyarık, İzmir Köfte, Et Sote (benzer köfte/et yemekleri). Nihai sayı değil.
- 2026-12-03 — GUI yeniden tasarlandı: çerçevesiz pencere, çini renkleri (kobalt/turkuaz/kırmızı/altın), Selçuklu sekiz köşeli yıldız deseni ve lale rozeti (hepsi QPainter ile çizilir, görsel dosya yok).
- 2026-12-03 — GUI ikinci tasarım turu: gezinme başlığın içine alındı; ana tahmin büyük serif başlık + animasyonlu güven halkası; yemek başına tek cümlelik açıklama (app/dish_info.py); süslü çerçeveli görüntü alanı; kartlara gölge; Sonuçlar sekmesinde metrik kutucukları ve F1'e göre renkli tablo; "Model nasıl çalışıyor" 6 adımlı akış şeması. Not: Qt, border-radius düğme yüksekliğinin yarısını aşarsa köşeleri yuvarlamıyor (16 px'e düşürüldü).
- 2026-12-03 19:18 — OOD reddi (r18_160_preview): skor=energy, eşik=1.930 (ID val %95 kabul). Held-out ort. AUROC=0.874; ID test yanlış-red=0.059; dış baklava kabul=nan
- 2026-12-03 19:24 — OOD reddi (r18_160_preview): skor=energy, eşik=1.930 (ID val %95 kabul). Held-out ort. AUROC=0.874; ID test yanlış-red=0.059; dış baklava kabul=0.86
- 2026-12-03 19:30 — OOD reddi (r18_160_preview): skor=energy, eşik=2.166 (ID val %90 kabul). Held-out ort. AUROC=0.874; ID test yanlış-red=0.111; dış baklava kabul=0.81
- 2026-12-04 17:41 — OOD reddi (cnx_s42): skor=msp, eşik=0.642 (ID val %90 kabul). Held-out ort. AUROC=0.961; ID test yanlış-red=0.115; dış baklava kabul=0.82

## 2026-12-07 — Sınıf genişletme notları
- HF alpsahin v3 (102 sınıf) ve Combined (125) tarandı: İskender var (471), İnegöl köfte ve yağlama yok. Kaggle'da uygun set bulunamadı (doğrulanamadı).
- Sandbox denemesi: Adana Kebap 452 ham -> 125 kopya (10 birebir, 115 yakın) atıldı; kestirme kontrolü dengeli doğruluk 0,62.
- Eski "Kebap" sınıfı gözle bakıldığında Adana, şiş, döner dürüm karışık.
- 2026-12-07 23:09 — OOD reddi (cnx34_s42): skor=msp, eşik=0.550 (ID val %90 kabul). Held-out ort. AUROC=0.955; ID test yanlış-red=0.108; dış baklava kabul=0.81
- 2026-12-07 23:10 — Kebap incelemesi (cnx34_s42): şüpheli {'Adana Kebap': 0, 'İskender': 0, 'Döner': 0}, uygulanmadı.

## 2026-12-07 — Canlı test hataları (Mac)
- Kamera: `No module named PySide6.QtMultimedia` → PySide6-Addons kurulu değil; requirements'a eklendi, uygulama artık net mesaj veriyor.
- URL: "cannot identify image file" → adres görüntü değil HTML sayfasıydı (ya da AVIF/HEIC). load_image artık gerçek tarayıcı User-Agent'ı yollar, sayfa ise og:image / ilk <img> adresini bulur, olmazsa anlaşılır hata verir.

## 2026-12-07 — Kamera takılması
- Neden: her kamera karesi (tam çözünürlük) PIL'e çevrilip bulanık arka plan + Lanczos ile yeniden örnekleniyordu; canlı tahmin arayüz iş parçacığında, CPU'da, 700 ms'de bir koşuyordu.
- Çözüm: önizleme QImage olarak doğrudan çizilir (~22 kare/sn sınırı); canlı tahmin arka plan iş parçacığında, 640 px'e küçültülmüş kareyle, meşgulken kare atlanarak; model Apple GPU'sunda (MPS), Grad-CAM MPS'te hata verirse CPU'ya döner; Predictor kilidi ile eşzamanlılık.
- Not: PySide6 için `.venv` (--system-site-packages --ignore-installed) kullanıldı; conda PySide6 + pip wheel karışımı libshiboken6 hatası veriyordu. Kamera izni macOS'ta uygulamayı başlatan terminale/IDE'ye aittir (Sistem Ayarları > Gizlilik > Kamera).

## 2026-12-10 — simple_cnn eklendi
- src/model.py: SimpleCNN; config.MODEL_CHOICES başına `simple_cnn`; train.py'de bu model için varsayılanlar (epochs_head=0, epochs_ft=40, lr 2e-3, 160 px, batch 64, patience 8, pretrained=False).
- Grad-CAM katmanı features[-1] (10×10×256 @160), OOD özellikleri 256 boyutlu (classifier girişi) — rastgele girdiyle doğrulandı. Gerçek eğitim Mac'te koşulacak.
- Uygulamada "Model nasıl çalışıyor" metni simple_cnn için ayrı (sıfırdan, tek aşama).
- 2026-12-10 18:31 — OOD reddi (cnn_s42): skor=msp, eşik=0.291 (ID val %90 kabul). Held-out ort. AUROC=0.812; ID test yanlış-red=0.107; dış baklava kabul=0.78

## 2026-12-10 — Hata düzeltme + cnn_s42 sonucu
- desktop_app.py HowTab: simple_cnn metin düzenlemesinde eksik `+` → "TypeError: 'str' object is not callable"; düzeltildi, iki model adı için ifade değerlendirilerek doğrulandı.
- cnn_s42 (sade CNN, sıfırdan): test acc 0,7527, makro-F1 0,7521, MCC 0,7449, %95 GA acc [0,732; 0,774] (n=1557).
- OOD (cnn_s42): seçilen yöntem MSP, eşik 0,291 (%90 tutma); ortalama AUROC msp 0,812 / maxlogit 0,803 / energy 0,778 / mahalanobis 0,583. ID testte yanlış red %10,7, seçici doğruluk %80,2; dış Baklava'da kabul %77,5.

## 2026-12-15 — A2 poster
- Poster A2 (420x594 mm), Turkce, 3 sutun / 8 bolum (ornek_poster_YSA_A4.pdf yapisi). Ana model: sade CNN (cnn_s42); ConvNeXt-Tiny (cnx34_s42) karsilastirma/ust sinir.
- Kullanilan sayilar (test, n=1557): sade CNN dogruluk 0.7527 (GA 0.7322-0.7739), makro-F1 0.7521, MCC 0.7449, top-3 0.9101, ECE 0.077; ConvNeXt-T 0.8921 (0.8767-0.9082), 0.8919, 0.8887, 0.9653, 0.0794. McNemar (kesin) b=35, c=252, p=1.10e-41.
- Durustluk notlari posterde: karsilastirma esit degil (160 vs 224 px, sifirdan vs on egitimli); sade CNN tam yakinsamamis olabilir (egitim 0.836 / dogrulama 0.769, test edilmedi); Kebap etiket gurultusu olasi; "Tanimiyorum" suzgeci kusurlu.
- Kaynaklar (DOI Crossref ile dogrulandi): Kayikci vd. UBMK 2019 10.1109/UBMK.2019.8906992; Liu vd. CVPR 2022 10.1109/CVPR52688.2022.01167; McNemar 1947 10.1007/BF02295996.
- Yer tutucular: e-posta, donem/sergi tarihi/yer, QR kod. Sekiller: results/poster/ (bulut calisma klasoru), kodu Claude Science hucrelerinde.
- 2026-12-15 (poster, devam): Veri seti test kismindan 6 ornek yemek fotografi eklendi (Sekil 1; baklava, lahmacun, simit, yaprak sarma, hunkar begendi, lokum); filigranli goruntuler elendi. Sekiller yeniden numaralandi (mimari Sekil 2 ... karisiklik Sekil 5). Gorseller web kaynakli, lisans belirsiz; atif [1] (Kayikci vd., UBMK 2019).
- 2026-12-15 (poster, yalnizca CNN): Karar: poster yalnizca sade CNN'i anlatir; ConvNeXt-Tiny karsilastirmasi, McNemar ve ilgili kaynaklar (Liu vd., McNemar) posterden cikarildi (artifacts/cnx34_s42 duruyor, rapora gerekirse girer). Sekiller cnn_s42 verisinden yeniden cizildi: Sekil 3 egitim+dogrulama dogrulugu (egitim 0,836 / dogrulama 0,769), Sekil 4 en dusuk F1'li 12 sinif, Sekil 5 en sik 5 karisiklik. Tablo 1 tek model: dogruluk 0,753 (0,732-0,774), makro-F1 0,752 (0,728-0,771), MCC 0,745, ilk 3 0,910, ECE 0,077. Kaynak: yalnizca Kayikci vd. [1].
- 2026-12-15 (poster, duzenleme): Her bolum kutuya alindi, baslik ortalandi, iletisim bolumune ad/numara/e-posta eklendi, QR (GitHub deposu: github.com/MelihKotman/turk-yemek-tanima) kondu. Kaynaklar 6'ya cikti, hepsinin DOI'si Crossref/DataCite'tan dogrulandi: Kayikci vd. UBMK 2019 (10.1109/UBMK.2019.8906992), VGG (10.48550/arXiv.1409.1556), BatchNorm (10.48550/arXiv.1502.03167), Network in Network (10.48550/arXiv.1312.4400), AdamW (10.48550/arXiv.1711.05101), Szegedy vd. CVPR 2016 (10.1109/CVPR.2016.308). Sekil 5 Bulgular kutusuna tasindi.
- 2026-12-15 (git): yerel git deposu olusturuldu (ilk commit f7c957f). GitHub'da repo olusturulamadi (baglayici 403, tarayici oturumu yok); repo acilinca `git push -u origin main` ile gonderilecek.

- 2026-12-16: README yeniden yazildi (kullanilan araclar, sonuclar, durust notlar); arayuz ekran goruntuleri tools/make_screenshots.py ile cnn_s42 modeliyle uretildi (docs/). Depo GitHub: MelihKotman/Turk-Yemegi-Tanima.
