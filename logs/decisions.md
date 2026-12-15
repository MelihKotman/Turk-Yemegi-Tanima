# Karar günlüğü

Her kayıt: ne karar verildi, neden, hangi alternatif elendi. Rapor/makale yazarken
"neden böyle yaptınız?" sorusunun cevabı burada.

### 2026-12-03 — Konu: F1 yerine Türk yemeği tanıma
- **Gerekçe:** F1 sıralama tahmini somut bir kullanıcıya sahip değildi ("kim, ne için kullanır?" cevaplanamıyordu). Yeni konunun tek cümlelik kullanımı: "tabağı kameraya tut, yemeğin adını söylesin". Hocanın canlı test şartı (kamera / internetten görsel) bu konuyla doğal olarak karşılanır.
- **Elenen alternatifler:** atık ayrıştırma (veri kalitesi doğrulanmadı), bitki yaprağı hastalığı (çok yapılmış), Türk İşaret Dili (veri ve el takibi riski).

### 2026-12-03 — Veri: TurkishFoods-25 (Hugging Face)
- **Gerekçe:** 11.461 görüntü, 25 sınıf, hazır train/eval/test bölünmesi, ~116 MB (laptopta rahat). Kaynak: Kayıkçı, Başol, Dörter, UBMK 2019.
- **Risk:** Lisans belirsiz (HF'de Apache-2.0 yazıyor ama veri yükleyiciye ait değil; görüntüler web kaynaklı). Veri depoya konmaz, indirme betiği + atıf verilir. Yerel akademik kullanım.
- **Elenen alternatifler:** TurkishFoods-15 (daha küçük, lisans yok), Food-101 (Türk yemeği neredeyse yok, lisans "unknown").

### 2026-12-03 — Kopya (sızıntı) temizliği
- **Gerekçe:** Web'den kazınan veride aynı fotoğraf bölümler arasında bulunabilir. Ölçüm: train içinde 66 birebir kopya; test'in 10'u train'de birebir; ~%2,6'sı 64-bit dHash ile Hamming ≤ 4 yakın-kopya. Hepsi eval/test'ten çıkarıldı; train'de etiketi çelişen kopya grupları tamamen atıldı. Böylece test doğruluğu şişmez.
- **Elenen alternatif:** Hazır bölünmeye olduğu gibi güvenmek (sızıntıyı gizler).

### 2026-12-03 — Model: önceden eğitilmiş omurga (transfer learning), hazır kütüphane
- **Gerekçe:** Kullanıcı (Melih) hocanın "kendi yazmanız şartıyla" kısıtını bu proje için gevşetti ve hazır kütüphane modelini seçti. ~9 bin eğitim görüntüsü ve küçük görüntülerle (medyan ≈ 260×194) ImageNet ağırlıkları sıfırdan eğitilen CNN'den daha iyi bekleniyor. torchvision modelleri; son katman 25 sınıfa göre yeniden kuruldu.
- **Not:** Hoca "kendi yazmanız" derse savunma noktası: bu bir karar, gerekçesi ve ablasyonu (`--no-pretrained`) ile karşılaştırması raporda var.
- **Aday omurgalar:** resnet18, resnet50, efficientnet_b0 (varsayılan), mobilenet_v3_large. Seçim doğrulama makro-F1'ine göre yapılır.

### 2026-12-03 — Eğitim: iki aşama, makro-F1 ile model seçimi
- **Gerekçe:** Aşama 1'de yalnız kafa eğitilir (rastgele kafa gradyanları önceden eğitilmiş özellikleri bozmasın), aşama 2'de tüm ağ küçük LR ile ince ayarlanır. Sınıflar dengesiz (181–706) olduğu için sınıf ağırlıklı kayıp + etiket yumuşatma 0,1 ve doğruluk yerine makro-F1 ile erken durdurma.

### 2026-12-03 — Değerlendirme protokolü
- **Gerekçe:** Seçimler yalnızca doğrulama kümesinde; test'e eğitim sonunda bir kez bakılır. Metrikler: doğruluk, makro P/R/F1, MCC, top-3, karışıklık matrisi, bootstrap %95 GA, ECE; modeller arası McNemar (tam, iki yönlü); çoklu tohum ortalama ± std.
- **Elenen alternatif:** Yalnız doğruluk (dengesiz sınıflarda yanıltıcı).

### 2026-12-03 — GUI: PySide6 masaüstü uygulaması
- **Gerekçe:** Hocanın canlı test şartı: internetten açılan görsel (panodan yapıştır, URL, sürükle-bırak), dosya ve laptop kamerası (QtMultimedia, canlı tahmin dahil). "Model nasıl çalışıyor" sekmesi + Grad-CAM savunma sorularına hazırlık içindir. "Günlük" sekmesi log kaydını uygulamanın içine koyar.

### 2026-12-03 19:32 — Açık-küme reddi: enerji skoru, %90 kabul eşiği
- **Gerekçe:** Softmax kapalı-kümedir; eşik yalnız ID doğrulamadan, skor türü OOD'nin yarısında seçildi, sonuç diğer yarıda. Önizleme modelinde held-out AUROC 0,87; %90 kabulde yanlış red %11, yemek-dışı %46-68 reddedildi.
- **Elenen alternatifler:** Yalnız MSP (AUROC 0,84), Mahalanobis (CIFAR/Food-101'de zayıf, ort. 0,83), sabit güven eşiği

### 2026-12-03 19:32 — Fotoğraf alanı: çerçeve kaldırıldı, bulanık arka plan + sınırlı büyütme (≤1,6×)
- **Gerekçe:** Pikselleşmenin sebebi 275×183 görüntülerin ~600 px'e büyütülmesiydi; Grad-CAM ise 160 px'lik kırpmayı büyütüyordu.
- **Elenen alternatifler:** Süslü altın çerçeve + köşe yıldızları (özensiz bulundu)

### 2026-12-03 21:41 — GUI üçüncü tasarım: turkuaz + Türk kırmızısı, krem kâğıt, düz düğmeler, yeni lale logosu, gömülü yazı tipleri
- **Gerekçe:** Lacivert/altın gradyanlı görünüm 'yapay zekâ şablonu' gibi bulundu. İznik turkuazı ve bayrak kırmızısına geçildi; parlak gradyan/gölge azaltıldı. Yazı tipleri (DM Serif Display, Lato; SIL OFL) app/fonts içinde gömülü, böylece her bilgisayarda aynı görünür.
- **Elenen alternatifler:** Nunito değişken yazı tipi (Qt'de ağırlık seçimi güvenilmez, ince göründü)

### 2026-12-03 21:56 — GUI dördüncü tasarım: yan menü + kilim şeridi, modern kartlar
- **Gerekçe:** Üst başlıklı klasik düzen 'eski' bulundu. Turkuaz yan menü, sade krem zemin, ince kırmızı/turkuaz kilim şeridi, beyaz yumuşak kartlar; Sonuçlar'da çubuk grafik ve yerleşik (tıklanabilir) karışıklık matrisi.
- **Elenen alternatifler:** Üst banner + çini deseni zemin

### 2026-12-03 21:56 — Omurga adayları genişletildi: efficientnet_v2_s, convnext_tiny; Mac için MPS
- **Gerekçe:** Kullanıcı Mac'te daha güçlü omurga istedi. ConvNeXt-T saf CNN'dir (ViT değil), CNN şartını korur. Seçim Optuna ile doğrulama makro-F1'ine göre yapılacak.
- **Elenen alternatifler:** ViT/Swin (CNN şartından çıkar, küçük veride daha riskli)

### 2026-12-07 17:40 — Sınıf sayısı 25 → 34: Adana Kebap, İskender, Döner, Tantuni, Kokoreç, Menemen, Mercimek Çorbası, Kıymalı Pide, Sütlaç
- **Gerekçe:** Kullanıcı isteği (Kebap/İskender/Döner/Adana ayrışsın, daha çok yemek). Kaynak HF alpsahin/Turkish-Food-Dataset-v3. Yeni görüntüler 256² ~45KB, orijinaller ~260x185 ~10KB: kestirme riski olduğundan boyut/JPEG dağılımına eşlendi; yakın-kopya (dHash<=4) elendi; %70/15/15 tabakalı bölme. Eski 'Kebap' klasörü Adana/şiş/döner karışık; eğitimde model destekli temizlik aracı (tools/review_kebap.py), val/test'e dokunulmaz.
- **Elenen alternatifler:** Yalnız İskender eklemek; 102 sınıfın hepsi; İnegöl köfte/yağlama (açık veri yok); Kaggle (uygun set bulunamadı, doğrulanamadı).

### 2026-12-07 23:15 — Optuna yapılmayacak; proje "ders bitirme projesi" kapsamında tutulacak
- **Gerekçe:** Kullanıcı kararı. Bir ConvNeXt-T denemesi ≈ 4,8 saat (cnx34_s42: 289,6 dk, MacBook Air/MPS); 20 denemelik arama bu donanımda gerçekçi değil. Model seçimi bunun yerine aynı veri/ayarla az sayıda omurganın doğrulama makro-F1 karşılaştırması ve elde edilen modelin dürüst raporu ile savunulacak.
- **Elenen alternatifler:** Küçük omurgada (effb0@160) Optuna; ConvNeXt'te çoklu tohum (~14 saat).

### 2026-12-07 23:15 — Eski 'Kebap' sınıfı olduğu gibi bırakıldı (review_kebap uygulanmadı)
- **Gerekçe:** tools/review_kebap cnx34_s42 → 0 şüpheli, ama model bu eğitim görüntülerini ezberlediği için (eğitim doğruluğu 0,999) bu sonuç temizlik kanıtı değil. Elle bakışta Adana/şiş/döner dürüm karışıklığı görülmüştü. Raporda sınırlılık olarak yazılacak; Kebap/Adana/Döner/İskender F1 0,81–0,84.
- **Elenen alternatifler:** Elle etiketleme; yalnız yeni sınıflarla eğitilmiş sondayla puanlama.

## 2026-12-10 — Ana model: kendi yazdığımız sade CNN (sıfırdan)
- **Karar:** Ana model `simple_cnn` (src/model.py): 5 blok × [Conv3x3-BN-ReLU]×2 + MaxPool, kanallar 32-64-128-256-256, global ortalama havuzlama, Dropout 0,3, Linear. ~2,36 M parametre. Rastgele (Kaiming) başlangıç, önceden eğitilmiş ağırlık yok. Eğitim: tek aşama, AdamW lr 2e-3 + kosinüs, 40 epoch, erken durdurma sabrı 8, 160 px, batch 64.
- **Gerekçe:** Hoca "modeli sıfırdan kuracaksınız, kütüphane kullanabilirsiniz" dedi. Sıkı okumada ImageNet ağırlıklı ConvNeXt kabul edilmeyebilir; sade CNN her iki okumayı da karşılar (PyTorch kütüphane olarak serbest). CNN görüntü sınıflandırma için doğal seçim.
- **Elenen:** (a) yalnızca ConvNeXt-Tiny transfer öğrenme: sıkı okumada risk. (b) `--no-pretrained` ConvNeXt: büyük ağ bu veriyle sıfırdan zayıf kalır, "kendi modelimiz" savunması da zayıf.
- **Not:** `cnx34_s42` (ImageNet'li ConvNeXt-Tiny) karşılaştırma/üst sınır olarak raporda kalır; sade CNN'in daha düşük çıkması beklenir ve dürüstçe yazılacak.
