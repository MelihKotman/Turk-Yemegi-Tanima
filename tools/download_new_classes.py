"""Genişletme sınıflarını (Adana Kebap, İskender, Döner, ...) indirir ve bölümlere ayırır.

Kaynak: Hugging Face `alpsahin/Turkish-Food-Dataset-v3` (sınıf adı sütunu + 256x256 ham görüntü).
Yalnızca gereken satır grupları okunur (≈200 MB), tüm 2,8 GB inmez.

Yaptıkları (hepsi data/raw_new/report.json'a yazılır):
  1. Birebir (MD5) ve yakın (dHash <= 4) kopyaları sınıf içi ve sınıflar arası eler.
  2. ALAN EŞLEME: yeni görüntüler 256x256 kare ve ~45 KB; TurkishFoods-25 görüntüleri ~260x185 ve
     ~10 KB. Bunlar düzeltilmezse model "yemeği" değil "çözünürlük/en-boy oranı"nı öğrenir
     (kestirme/shortcut). Her yeni görüntü, orijinal eğitim kümesinden rastgele seçilen bir boyuta
     ortadan kırpılıp küçültülür ve benzer kaliteyle JPEG'e kodlanır.
  3. Kestirme kontrolü: yalnızca (genişlik, yükseklik, bayt) ile "yeni mi eski mi" tahmini yapan
     basit bir sınıflandırıcının dengeli doğruluğu raporlanır (0,5'e yakın olması istenir).
  4. Sınıf başına %70/%15/%15 tabakalı bölme (tohum 42) -> new-train/new-eval/new-test.parquet.

Kullanım:
    python tools/download_new_classes.py
Kendi fotoğrafların için (config.NEW_CLASSES'te hf=None olan sınıflar): data/own/<Ad>/*.jpg
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import BASE_CLASS_NAMES, DATA_NEW, DATA_RAW, NEW_CLASSES, OWN_DIR  # noqa: E402
from src.data import _min_hamming, dhash64  # noqa: E402

REPO = "alpsahin/Turkish-Food-Dataset-v3"
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def retry(fn, tries=6):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            wait = 20 * (k + 1)
            print(f"  hata ({type(e).__name__}); {wait}s sonra tekrar ({k + 1}/{tries})", flush=True)
            time.sleep(wait)
    raise RuntimeError("indirme başarısız")


def fetch_hf(wanted: dict[str, int], shards: list[int] | None):
    """wanted: {hf_sinif_adi: global_etiket}. [(bytes, etiket, kaynak_sinif)] döndürür."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{REPO}/data/*.parquet"))
    if shards is not None:
        files = [files[i] for i in shards]
    out = []
    for f in files:
        print("kabuk:", f.split("/")[-1], flush=True)

        def work(f=f):
            res = []
            with fs.open(f, "rb") as fh:
                pf = pq.ParquetFile(fh)
                for rg in range(pf.num_row_groups):
                    cls = pf.read_row_group(rg, columns=["class"]).column("class").to_pylist()
                    if not any(c in wanted for c in cls):
                        continue
                    t = pf.read_row_group(rg, columns=["raw-img", "class"]).to_pylist()
                    res += [(r["raw-img"]["bytes"], wanted[r["class"]], r["class"])
                            for r in t if r["class"] in wanted]
            return res

        got = retry(work)
        print(f"  {len(got)} görüntü", flush=True)
        out += got
    return out


def fetch_own(label_by_name: dict[str, int]):
    out = []
    for name, lab in label_by_name.items():
        d = OWN_DIR / name
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() in EXT:
                out.append((p.read_bytes(), lab, name))
    return out


def dedup(items):
    seen, kept, dh = set(), [], np.zeros((0, 8), dtype=np.uint8)
    rows, rej = [], {"md5": 0, "near": 0, "unreadable": 0}
    for b, lab, src in items:
        h = hashlib.md5(b).hexdigest()
        if h in seen:
            rej["md5"] += 1
            continue
        try:
            d = dhash64(b)
        except Exception:  # noqa: BLE001
            rej["unreadable"] += 1
            continue
        if _min_hamming(dh, d) <= 4:
            rej["near"] += 1
            continue
        seen.add(h)
        rows.append(d)
        dh = np.stack(rows)
        kept.append((b, lab, src))
    return kept, rej


def match_domain(b: bytes, size: tuple[int, int], quality: int) -> bytes:
    w, h = size
    im = Image.open(io.BytesIO(b)).convert("RGB")
    W, H = im.size
    target = w / h
    if W / H > target:                      # çok geniş: yanlardan kırp
        nw = int(round(H * target)); x0 = (W - nw) // 2
        im = im.crop((x0, 0, x0 + nw, H))
    else:                                   # çok uzun: alt/üstten kırp
        nh = int(round(W / target)); y0 = (H - nh) // 2
        im = im.crop((0, y0, W, y0 + nh))
    im = im.resize((w, h), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def orig_stats():
    df = pd.read_parquet(DATA_RAW / "train-00000-of-00001.parquet")
    sizes, nbytes = [], []
    for r in df["image"]:
        sizes.append(Image.open(io.BytesIO(r["bytes"])).size)
        nbytes.append(len(r["bytes"]))
    return sizes, np.asarray(nbytes)


def pick_quality(sample_items, sizes, target_bytes, rng):
    best, err = 75, 1e18
    for q in (50, 55, 60, 65, 70, 75, 80, 85, 90):
        m = np.mean([len(match_domain(b, sizes[rng.integers(len(sizes))], q)) for b, _, _ in sample_items])
        if abs(m - target_bytes) < err:
            best, err = q, abs(m - target_bytes)
    return best


def shortcut_check(old_meta: np.ndarray, new_meta: np.ndarray) -> float:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import cross_val_predict
    n = min(len(old_meta), len(new_meta))
    rng = np.random.default_rng(0)
    X = np.vstack([old_meta[rng.choice(len(old_meta), n, replace=False)],
                   new_meta[rng.choice(len(new_meta), n, replace=False)]])
    y = np.r_[np.zeros(n), np.ones(n)]
    p = cross_val_predict(GradientBoostingClassifier(n_estimators=60, max_depth=3, random_state=0), X, y, cv=5)
    return float(balanced_accuracy_score(y, p))


def to_table(rows):
    return pa.table({
        "image": pa.array([{"bytes": b, "path": None} for b, _ in rows],
                          type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "label": pa.array([l for _, l in rows], type=pa.int64()),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA_NEW))
    ap.add_argument("--shards", type=int, nargs="*", default=None, help="sadece sınama için (örn. 0)")
    ap.add_argument("--allow-missing", action="store_true", help="verisi olmayan sınıf hata vermesin (sınama)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    base = len(BASE_CLASS_NAMES)
    wanted = {c["hf"]: base + i for i, c in enumerate(NEW_CLASSES) if c["hf"]}
    own = {c["name"]: base + i for i, c in enumerate(NEW_CLASSES) if not c["hf"]}
    items = fetch_hf(wanted, a.shards) + fetch_own(own)
    names = {base + i: c["name"] for i, c in enumerate(NEW_CLASSES)}
    raw_counts = {names[l]: sum(1 for _, x, _ in items if x == l) for l in names}
    print("ham sayılar:", raw_counts)
    empty = [n for n, k in raw_counts.items() if k == 0]
    if empty and not a.allow_missing:
        sys.exit(f"Verisi olmayan sınıf: {empty}. config.NEW_CLASSES'ten çıkar ya da data/own/<Ad>/ doldur.")

    items, rej = dedup(items)
    print("kopya temizliği:", rej, "kalan", len(items))

    sizes, old_bytes = orig_stats()
    sample = [items[i] for i in rng.choice(len(items), min(120, len(items)), replace=False)]
    q = pick_quality(sample, sizes, float(old_bytes.mean()), rng)
    print(f"JPEG kalitesi={q} (orijinal ort. {old_bytes.mean():.0f} bayt)")

    conv, new_meta = [], []
    for b, lab, _ in items:
        sz = sizes[rng.integers(len(sizes))]
        nb = match_domain(b, sz, q)
        conv.append((nb, lab)); new_meta.append((*sz, len(nb), sz[0] / sz[1]))
    old_meta = np.array([(w, h, nb, w / h) for (w, h), nb in zip(sizes, old_bytes)], dtype=float)
    new_meta = np.array(new_meta, dtype=float)
    sc = shortcut_check(old_meta, new_meta)
    print(f"kestirme kontrolü (yalnız boyut/bayt ile yeni-eski tahmini, dengeli doğruluk): {sc:.3f} (0,5 = iyi)")

    # tabakalı bölme
    split = {"train": [], "eval": [], "test": []}
    labs = np.array([l for _, l in conv])
    for l in sorted(set(labs.tolist())):
        idx = rng.permutation(np.where(labs == l)[0])
        n = len(idx); n_te = int(round(n * 0.15)); n_va = int(round(n * 0.15))
        split["test"] += [conv[i] for i in idx[:n_te]]
        split["eval"] += [conv[i] for i in idx[n_te:n_te + n_va]]
        split["train"] += [conv[i] for i in idx[n_te + n_va:]]
    for k, v in split.items():
        pq.write_table(to_table(v), out / f"new-{k}.parquet")
    rep = {"repo": REPO, "classes": {names[l]: int((labs == l).sum()) for l in names},
           "raw_counts": raw_counts, "removed": rej, "jpeg_quality": q,
           "shortcut_balanced_acc": sc,
           "splits": {k: len(v) for k, v in split.items()}, "seed": a.seed,
           "note": "Alan eşleme: orta kırpma + orijinal boyut dağılımı + benzer JPEG bayt boyutu."}
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
