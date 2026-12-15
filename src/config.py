"""Proje sabitleri ve deney yapılandırması."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw" / "data"
ARTIFACTS = ROOT / "artifacts"
LOGS = ROOT / "logs"

# Hugging Face etiket sırası (yunusserhat/TurkishFoods-25) — indeksler parquet etiketleriyle aynı
BASE_CLASS_NAMES = [
    "Aşure", "Baklava", "Biber Dolması", "Börek", "Çiğ Köfte", "Enginar",
    "Et Sote", "Gözleme", "Hamsi", "Hünkâr Beğendi", "İçli Köfte", "Ispanak",
    "İzmir Köfte", "Karnıyarık", "Kebap", "Kısır", "Kuru Fasulye", "Lahmacun",
    "Lokum", "Mantı", "Mücver", "Pirinç Pilavı", "Simit", "Taze Fasulye",
    "Yaprak Sarma",
]

# Genişletme sınıfları (indeks 25'ten başlar). hf = alpsahin/Turkish-Food-Dataset-v3 sınıf adı;
# hf=None ise görüntüler data/own/<ad>/ klasöründen alınır (örn. İnegöl Köfte, Yağlama).
NEW_CLASSES = [
    {"name": "Adana Kebap",     "hf": "Adana-Kebap"},
    {"name": "İskender",        "hf": "Iskender"},
    {"name": "Döner",           "hf": "Doner"},
    {"name": "Tantuni",         "hf": "Tantuni"},
    {"name": "Kokoreç",         "hf": "Kokorec"},
    {"name": "Menemen",         "hf": "Menemen"},
    {"name": "Mercimek Çorbası", "hf": "Mercimek-Corbasi"},
    {"name": "Kıymalı Pide",    "hf": "Kiymali-Pide"},
    {"name": "Sütlaç",          "hf": "Sutlac"},
]
DATA_NEW = ROOT / "data" / "raw_new"          # tools/download_new_classes.py üretir
OWN_DIR = ROOT / "data" / "own"               # hf=None sınıfların kendi fotoğrafları
EXTENDED = (DATA_NEW / "new-train.parquet").exists()   # yeni veri varsa 25 + yeni sınıflar
CLASS_NAMES = BASE_CLASS_NAMES + [c["name"] for c in NEW_CLASSES] if EXTENDED else list(BASE_CLASS_NAMES)
ALL_CLASS_NAMES = BASE_CLASS_NAMES + [c["name"] for c in NEW_CLASSES]   # eski koşular ilk n tanesini kullanır
NUM_CLASSES = len(CLASS_NAMES)

# simple_cnn: kendi yazdığımız sade CNN (sıfırdan, rastgele başlangıç). Diğerleri torchvision, ImageNet önceden eğitilmiş.
MODEL_CHOICES = ["simple_cnn", "resnet18", "resnet50", "efficientnet_b0", "mobilenet_v3_large",
                 "efficientnet_v2_s", "convnext_tiny"]
EXTRA_DIR = ROOT / "data" / "extra"   # kendi fotoğrafların: data/extra/<Sınıf Adı>/*.jpg


@dataclass
class Config:
    model: str = "efficientnet_b0"
    img_size: int = 224
    batch_size: int = 32
    epochs_head: int = 3        # 1. aşama: yalnızca sınıflandırıcı kafa
    epochs_ft: int = 12         # 2. aşama: tüm ağ ince ayar
    lr_head: float = 1e-3
    lr_ft: float = 2e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    class_weighted_loss: bool = True
    patience: int = 4           # doğrulama makro-F1 üzerinde erken durdurma
    seed: int = 42
    num_workers: int = 2
    max_hamming: int = 4        # yakın-kopya eşiği (64 bitlik dHash)
    extra_dir: str | None = None
    quick: bool = False         # duman testi: küçük alt küme, düşük çözünürlük
    pretrained: bool = True
