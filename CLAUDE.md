# CLAUDE.md — Türk Yemeği Tanıma (YSA vize sonrası projesi)

Bu dosya Claude Code'un her oturumda okuduğu bağlamdır. Oturum kapanınca konuşma gider, bu dosya ve `logs/` kalır.

## Amaç ve kullanıcı
Tabağın fotoğrafından 25 Türk yemeğinden hangisi olduğunu söyleyen masaüstü uygulaması. Ders: Yapay Sinir Ağları (BAİBÜ), hoca ödevi: veri + model serbest, GUI zorunlu, canlı test (internetten açılan görsel, laptop kamerası ya da hocanın verdiği veri), metrikler istatistikle, **her seçim savunulabilmeli**.
Sahibi: Melih (Türkçe konuşur; doğrudan ve dürüst iletişim, akıl yürütmeyi birlikte yapmayı sever).

## Kesin kurallar
1. **Log kaydı zorunlu.** Her anlamlı karar `logs/decisions.md`'ye (karar + gerekçe + elenen alternatif), her koşu `logs/experiments.csv`'ye (otomatik), serbest notlar `logs/dev_log.md`'ye. `src/log.py` yardımcılarını kullan.
2. **Test kümesine yalnızca eğitim sonunda bir kez bak.** Model/hiperparametre seçimi doğrulama makro-F1'ine göre.
3. **Sonuç kötüyse kötü yaz.** Küçük bir model pretrained'ın altında kalabilir; ablasyon ve dürüst rapor, şişirilmiş sayıdan iyidir.
4. **Makale/bildiri önerirken DOI ver.** DOI doğrulanamıyorsa "doğrulanamadı" yaz, uydurma.
5. Veri depoya girmez (`data/raw/` gitignore'da); lisans belirsiz, atıf zorunlu (Kayıkçı, Başol, Dörter, UBMK 2019).

## Dizin
- `src/config.py` sabitler + `Config`; `src/data.py` yükleme, **kopya temizliği (dHash)**, dönüşümler
- `src/model.py` torchvision omurga + yeni kafa; `src/train.py` 2 aşamalı eğitim (CLI)
- `src/evaluate.py` metrikler, bootstrap GA, McNemar, ECE; `src/compare.py` çoklu tohum özeti
- `src/explain.py` Grad-CAM; `src/predict.py` çıkarım (GUI ile ortak)
- `app/desktop_app.py` PySide6 GUI (Tanı / Model nasıl çalışıyor / Sonuçlar / Günlük)
- `artifacts/<koşu>/` best.pt (gitignore), metrics.json, history.csv, confusion_matrix.png, test_preds.npz

## Komutlar
```
pip install -r requirements.txt
python tools/download_data.py
python -m src.train --run effb0_s42                      # varsayılan: efficientnet_b0
python -m src.train --run cnn_s42 --model simple_cnn          # ANA MODEL: sade CNN, sıfırdan
python -m src.train --run r18_s42 --model resnet18
python -m src.train --run effb0_scratch --no-pretrained  # ablasyon
python tools/download_ood.py     # bir kez: OOD verisi (~900 MB)
python -m src.ood <koşu>   # 'Tanımıyorum' kalibrasyonu → artifacts/<koşu>/ood.json (her yeni model için yeniden!)
python -m src.compare summary effb0_s1 effb0_s2 effb0_s3
python -m src.compare mcnemar effb0_s42 r18_s42
python -m app.desktop_app --run effb0_s42
```

## Sınıf genişletme (2026-12-07)
`python tools/download_new_classes.py` → `data/raw_new/` varsa `config.EXTENDED=True` ve sınıf sayısı 34 olur (eski 25'lik koşular yine çalışır; sınıf listesi checkpoint'ten okunur). Ayrıntı README'de. Kebap çakışması: `python -m tools.review_kebap <koşu>`. İnegöl köfte / yağlama açık veri yok: `NEW_CLASSES` + `data/own/<Ad>/`.

## Yapılacaklar (sıra)
1. 4 omurgayı tek tohumla koş, doğrulama makro-F1'e göre en iyiyi seç.
2. Kazananı 3 tohumla tekrarla (ortalama ± std), McNemar ile ikinciye karşı sına.
3. Ablasyonlar: `--no-pretrained`, `--no-class-weights`, görüntü boyutu 160/224/288.
4. En çok karışan sınıf çiftlerini karışıklık matrisinden çıkar, Grad-CAM ile hata analizi.
5. Hocaya canlı test provası: kamera, panodan yapıştırma, URL.
6. Rapor: karar günlüğünden ve deney günlüğünden derle.

## Bilinen kısıtlar
- Görüntüler web kaynaklı; kalabalık / çok yemekli tabaklar dağılım dışıdır. Model yalnız 25 sınıfı bilir (düşük güven uyarısı kısmen yakalar).
- Kopya temizliği eşiği (dHash ≤ 4) sezgiseldir; eşik `Config.max_hamming`.
