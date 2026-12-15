"""Veri zenginleştirme: kendi fotoğraflarını eğitim kümesine güvenle ekle.

Klasör düzeni:  data/extra/<Sınıf Adı>/*.jpg   (ör. data/extra/Mantı/foto1.jpg)
Sınıf adı CLASS_NAMES ile aynı olmalı (büyük/küçük harf ve Türkçe karakter farkı tolere edilir).

Sızıntı koruması (sonuçların geçerliliği için ŞART):
  * eğitimde zaten olan görüntüler (MD5) atılır,
  * doğrulama/test kümesindeki bir görüntüye 64-bit dHash'te Hamming <= max_hamming
    olanlar atılır — yani test görüntüsünün kopyası eğitime sızamaz,
  * eklenen görüntüler kendi içinde de tekilleştirilir.
Yalnızca EĞİTİM kümesine eklenir; doğrulama ve test değişmez, böylece
eski ve yeni sonuçlar karşılaştırılabilir.
"""
from __future__ import annotations

import hashlib
import unicodedata
from pathlib import Path

import numpy as np

from .config import CLASS_NAMES, EXTRA_DIR
from .data import _min_hamming, dhash64, load_split
from .log import log_note

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _norm(s: str) -> str:
    s = s.replace("ı", "i").replace("İ", "i")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum())


def load_extra(root: Path | None = None, max_hamming: int = 4):
    root = Path(root or EXTRA_DIR)
    if not root.exists():
        return [], np.zeros(0, dtype=np.int64), {"found": 0, "kept": 0}
    lookup = {_norm(n): i for i, n in enumerate(CLASS_NAMES)}
    tr_md5 = {hashlib.md5(b).hexdigest() for b in load_split("train")[0]}
    ref = np.stack([dhash64(b) for s in ("val", "test") for b in load_split(s)[0]])
    imgs, labels, seen = [], [], set()
    rep = {"found": 0, "unknown_folder": [], "dup_train": 0, "near_valtest": 0, "dup_extra": 0,
           "unreadable": 0}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        cls = lookup.get(_norm(d.name))
        if cls is None:
            rep["unknown_folder"].append(d.name)
            continue
        for f in sorted(d.rglob("*")):
            if f.suffix.lower() not in EXT:
                continue
            rep["found"] += 1
            b = f.read_bytes()
            h = hashlib.md5(b).hexdigest()
            if h in tr_md5:
                rep["dup_train"] += 1; continue
            if h in seen:
                rep["dup_extra"] += 1; continue
            try:
                dh = dhash64(b)
            except Exception:  # noqa: BLE001
                rep["unreadable"] += 1; continue
            if _min_hamming(ref, dh) <= max_hamming:
                rep["near_valtest"] += 1; continue
            seen.add(h)
            imgs.append(b); labels.append(cls)
    rep["kept"] = len(imgs)
    rep["per_class"] = {CLASS_NAMES[c]: int((np.array(labels) == c).sum()) for c in sorted(set(labels))}
    log_note(f"Ekstra veri ({root}): bulunan {rep['found']}, tutulan {rep['kept']}, "
             f"eğitim kopyası {rep['dup_train']}, val/test'e yakın {rep['near_valtest']}, "
             f"kendi içinde kopya {rep['dup_extra']}")
    return imgs, np.asarray(labels, dtype=np.int64), rep
