"""Veri yükleme, kopya (sızıntı) temizliği ve dönüşümler.

TurkishFoods-25 web'den toplanmış; aynı fotoğraf train ve test'e düşmüş
olabilir. Bu yüzden eval/test'ten, train'de birebir ya da neredeyse aynı
(64 bit dHash Hamming <= eşik) olan görüntüleri çıkarırız.
"""
from __future__ import annotations

import hashlib
import io
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .config import ARTIFACTS, DATA_NEW, DATA_RAW, EXTENDED, NUM_CLASSES

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SPLIT_FILES = {"train": "train", "val": "eval", "test": "test"}


NEW_FILES = {"train": "new-train", "val": "new-eval", "test": "new-test"}
FIXES = DATA_NEW / "fixes.json"   # tools/review_kebap.py --apply üretir (yalnızca EĞİTİM etiket düzeltmesi)


def _fixes() -> dict:
    if FIXES.exists():
        return json.loads(FIXES.read_text(encoding="utf-8"))
    return {"drop": [], "relabel": {}}


@lru_cache(maxsize=None)
def load_split(split: str):
    """Orijinal TurkishFoods-25 bölümü + (varsa) genişletme sınıfları (data/raw_new)."""
    df = pd.read_parquet(DATA_RAW / f"{SPLIT_FILES[split]}-00000-of-00001.parquet")
    imgs = [r["bytes"] for r in df["image"]]
    labels = df["label"].to_numpy(dtype=np.int64)
    if EXTENDED:
        nd = pd.read_parquet(DATA_NEW / f"{NEW_FILES[split]}.parquet")
        imgs = imgs + [r["bytes"] for r in nd["image"]]
        labels = np.concatenate([labels, nd["label"].to_numpy(dtype=np.int64)])
    if split == "train":                       # val/test etiketlerine ASLA dokunulmaz
        labels = labels.copy()
        for i, l in _fixes()["relabel"].items():
            labels[int(i)] = int(l)
    return imgs, labels


def dhash64(b: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(b)).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return np.packbits(bits)  # (8,) uint8


def _min_hamming(matrix: np.ndarray, q: np.ndarray) -> int:
    if len(matrix) == 0:
        return 64
    x = np.bitwise_xor(matrix, q)
    return int(np.unpackbits(x, axis=1).sum(axis=1).min())


def _apply_drops(obj: dict) -> dict:
    drop = set(_fixes()["drop"])
    if drop:
        obj = json.loads(json.dumps(obj))
        before = len(obj["keep"]["train"])
        obj["keep"]["train"] = [i for i in obj["keep"]["train"] if i not in drop]
        obj["report"]["train"]["review_dropped"] = before - len(obj["keep"]["train"])
    return obj


def build_clean_splits(max_hamming: int = 4, use_cache: bool = True) -> dict:
    """Her bölüm için tutulacak indeksleri ve temizlik raporunu döndürür."""
    cache = ARTIFACTS / f"dedup_{NUM_CLASSES}c.json"
    if not cache.exists() and NUM_CLASSES == 25 and (ARTIFACTS / "dedup.json").exists():
        cache = ARTIFACTS / "dedup.json"          # eski (25 sınıf) önbellek adı
    if use_cache and cache.exists():
        obj = json.loads(cache.read_text(encoding="utf-8"))
        if obj["report"]["max_hamming"] == max_hamming:
            return _apply_drops(obj)
    cache = ARTIFACTS / f"dedup_{NUM_CLASSES}c.json"

    raw = {s: load_split(s) for s in SPLIT_FILES}
    md5 = {s: [hashlib.md5(b).hexdigest() for b in raw[s][0]] for s in raw}
    dh = {s: np.stack([dhash64(b) for b in raw[s][0]]) for s in raw}

    # --- train: birebir kopyalar; etiketi çelişenleri tamamen at
    groups: dict[str, list[int]] = {}
    for i, h in enumerate(md5["train"]):
        groups.setdefault(h, []).append(i)
    keep_train, conflict_groups = [], 0
    for idxs in groups.values():
        labs = {int(raw["train"][1][i]) for i in idxs}
        if len(labs) > 1:
            conflict_groups += 1
            continue
        keep_train.append(idxs[0])
    keep_train.sort()
    train_md5_all = set(md5["train"])
    train_dh = dh["train"][keep_train]

    # --- val: train ile çakışanları at
    keep_val, drop_val_exact, drop_val_near = [], 0, 0
    for i, h in enumerate(md5["val"]):
        if h in train_md5_all:
            drop_val_exact += 1
        elif _min_hamming(train_dh, dh["val"][i]) <= max_hamming:
            drop_val_near += 1
        else:
            keep_val.append(i)
    val_md5 = {md5["val"][i] for i in keep_val}
    ref_dh = np.concatenate([train_dh, dh["val"][keep_val]]) if keep_val else train_dh

    # --- test: train ve val ile çakışanları at
    keep_test, drop_test_exact, drop_test_near = [], 0, 0
    for i, h in enumerate(md5["test"]):
        if h in train_md5_all or h in val_md5:
            drop_test_exact += 1
        elif _min_hamming(ref_dh, dh["test"][i]) <= max_hamming:
            drop_test_near += 1
        else:
            keep_test.append(i)

    report = {
        "max_hamming": max_hamming,
        "train": {"raw": len(md5["train"]), "kept": len(keep_train),
                  "removed_total": len(md5["train"]) - len(keep_train),
                  "label_conflict_groups_dropped": conflict_groups},
        "val": {"raw": len(md5["val"]), "kept": len(keep_val),
                "removed_exact": drop_val_exact, "removed_near": drop_val_near},
        "test": {"raw": len(md5["test"]), "kept": len(keep_test),
                 "removed_exact": drop_test_exact, "removed_near": drop_test_near},
    }
    obj = {"keep": {"train": keep_train, "val": keep_val, "test": keep_test}, "report": report}
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return _apply_drops(obj)


def make_transforms(img_size: int, train: bool):
    norm = T.Normalize(MEAN, STD)
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.55, 1.0), ratio=(0.8, 1.25)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(0.25, 0.25, 0.25, 0.03),
            T.ToTensor(), norm,
        ])
    return T.Compose([
        T.Resize(int(round(img_size * 1.14))),
        T.CenterCrop(img_size),
        T.ToTensor(), norm,
    ])


class FoodDataset(Dataset):
    def __init__(self, split: str, indices, transform, extra=None):
        imgs, labels = load_split(split)
        self.imgs = [imgs[i] for i in indices]
        self.labels = labels[np.asarray(indices, dtype=np.int64)]
        if extra is not None and len(extra[0]):          # kendi eklediğin eğitim görüntüleri
            self.imgs = self.imgs + list(extra[0])
            self.labels = np.concatenate([self.labels, np.asarray(extra[1], dtype=np.int64)])
        self.transform = transform

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        im = Image.open(io.BytesIO(self.imgs[i])).convert("RGB")
        return self.transform(im), int(self.labels[i])


def class_counts(labels: np.ndarray, num_classes: int) -> np.ndarray:
    return np.bincount(labels, minlength=num_classes).astype(np.float64)
