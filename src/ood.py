"""'Tanımıyorum' (açık-küme / OOD reddi) kalibrasyonu ve ölçümü.

Sorun: Softmax sınıflandırıcı kapalı-kümedir; 25 yemeğin hiçbirine benzemeyen
bir görüntüye de 25 sınıftan birini verir. Çözüm: bir "bu bir 25 yemekten biri
mi?" skoru ve bir eşik.

Dürüstlük kuralları (rapora aynen yazılabilir):
  1. Eşik SADECE dağılım-içi (ID) doğrulama kümesinden seçilir
     ("ID doğrulama örneklerinin %95'i kabul edilsin").
  2. Skor türü (MSP / max-logit / enerji) OOD verisinin YARISINDA (kalibrasyon
     yarısı) seçilir; sonuçlar hiç görülmemiş DİĞER YARIDA raporlanır.
  3. OOD kümeleri: CIFAR-10, Tiny-ImageNet, Oxford-Flowers (yemek değil)
     ve Food-101 (yemek ama Türk listesinde olmayan — zor/yakın-OOD).
  4. Food-101 'baklava' ayrıca dış-dağılım DOĞRULUK kontrolü: bu sınıf bizde
     var; farklı bir kaynaktan gelen baklava tanınıyor mu, reddediliyor mu?

Kullanım:  python -m src.ood [run_adı] [--per-set 600]
Çıktı:     artifacts/<run>/ood.json  (+ logs/dev_log.md notu)
"""
from __future__ import annotations

import argparse
import io
import json
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from .config import ARTIFACTS, CLASS_NAMES, NUM_CLASSES, ROOT
from .data import FoodDataset, build_clean_splits, load_split, make_transforms
from .log import log_note
from .model import build_model, head_module

OOD_DIR = ROOT / "data" / "ood"
SCORES = ("msp", "maxlogit", "energy", "mahalanobis")
# Food-101'de Türk listesindeki bir yemeğe çok benzeyen/aynı olanlar: yakın-OOD'dan çıkarılır
CONFUSABLE = {"baklava", "dumplings", "gyoza", "fried_rice", "risotto", "falafel",
              "hummus", "spring_rolls", "samosa"}

SOURCES = {
    "cifar10":  ("cifar10/plain_text/test-00000-of-00001.parquet", "img"),
    "tiny-imagenet": ("tiny-imagenet/data/valid-00000-of-00001-70d52db3c749a935.parquet", "image"),
    "flowers":  ("oxford-flowers/data/test-00000-of-00001-96eeec628415add6.parquet", "image"),
    "food101":  ("food101/data/validation-00000-of-00003.parquet", "image"),
}


def scores_from_logits(logits: np.ndarray) -> dict[str, np.ndarray]:
    """Hepsi: YÜKSEK = 'dağılım-içi'."""
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    lse = np.log(np.exp(z).sum(1)) + logits.max(1)
    return {"msp": p.max(1), "maxlogit": logits.max(1), "energy": lse}


@torch.no_grad()
def forward_all(model, name: str, x: torch.Tensor):
    """(logit, penultimate özellik) — özellik: son sınıflandırıcı katmanın girişi."""
    box = {}
    h = head_module(model, name).register_forward_pre_hook(lambda m, a: box.__setitem__("f", a[0].detach().flatten(1)))
    try:
        lg = model(x)
    finally:
        h.remove()
    return lg, box["f"]


def logits_for_images(model, name, images, tf, device, bs: int = 64):
    L, F = [], []
    for i in range(0, len(images), bs):
        x = torch.stack([tf(im.convert("RGB")) for im in images[i:i + bs]]).to(device)
        lg, f = forward_all(model, name, x)
        L.append(lg.cpu().numpy()); F.append(f.cpu().numpy())
    if not L:
        return np.zeros((0, 1)), np.zeros((0, 1))
    return np.concatenate(L), np.concatenate(F)


def fit_gaussians(feats: np.ndarray, labels: np.ndarray):
    """Sınıf ortalamaları + ortak kovaryansın tersi (Lee ve ark., NeurIPS 2018)."""
    mu = np.stack([feats[labels == c].mean(0) for c in range(int(labels.max()) + 1)])
    centered = feats - mu[labels]
    cov = centered.T @ centered / len(feats)
    prec = np.linalg.pinv(cov + 1e-4 * np.eye(cov.shape[0]))
    return mu, prec


def mahalanobis_score(feats: np.ndarray, mu: np.ndarray, prec: np.ndarray) -> np.ndarray:
    """-(en yakın sınıfa Mahalanobis uzaklığı)^2 ; yüksek = dağılım-içi."""
    d = np.stack([np.einsum("nd,de,ne->n", feats - m, prec, feats - m) for m in mu], 1)
    return -d.min(1)


def _open(b) -> Image.Image:
    return Image.open(io.BytesIO(b["bytes"])).convert("RGB")


def load_ood_images(name: str, n: int, seed: int = 0):
    path, col = SOURCES[name]
    t = pq.read_table(OOD_DIR / path)
    rng = np.random.RandomState(seed)
    labels = np.array(t.column("label").to_pylist())
    idx = np.arange(len(labels))
    if name == "food101":
        names = json.loads(pq.ParquetFile(OOD_DIR / path).schema_arrow.metadata[b"huggingface"]
                           )["info"]["features"]["label"]["names"]
        bad = {i for i, nm in enumerate(names) if nm in CONFUSABLE}
        idx = np.array([i for i in idx if labels[i] not in bad])
    pick = rng.choice(idx, size=min(n, len(idx)), replace=False)
    col_data = t.column(col)
    return [_open(col_data[int(i)].as_py()) for i in pick]


def load_baklava(n: int, seed: int = 0):
    path, col = "food101/data/validation-00001-of-00003.parquet", "image"
    t = pq.read_table(OOD_DIR / path)
    names = json.loads(pq.ParquetFile(OOD_DIR / path).schema_arrow.metadata[b"huggingface"]
                       )["info"]["features"]["label"]["names"]
    k = names.index("baklava")
    labels = np.array(t.column("label").to_pylist())
    idx = np.where(labels == k)[0]
    rng = np.random.RandomState(seed)
    pick = rng.choice(idx, size=min(n, len(idx)), replace=False)
    col_data = t.column(col)
    return [_open(col_data[int(i)].as_py()) for i in pick]


def fpr_at_tpr(id_s: np.ndarray, ood_s: np.ndarray, tpr: float = 0.95) -> float:
    """ID örneklerinin %95'i kabul edilirken OOD'nin yüzde kaçı yanlışlıkla kabul edilir."""
    thr = np.quantile(id_s, 1 - tpr)
    return float((ood_s >= thr).mean())


def auroc(id_s: np.ndarray, ood_s: np.ndarray) -> float:
    y = np.r_[np.ones(len(id_s)), np.zeros(len(ood_s))]
    return float(roc_auc_score(y, np.r_[id_s, ood_s]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default=None)
    ap.add_argument("--per-set", type=int, default=600)
    ap.add_argument("--retention", type=float, default=0.90)
    a = ap.parse_args()

    need = [OOD_DIR / v[0] for v in SOURCES.values()] + [OOD_DIR / "food101/data/validation-00001-of-00003.parquet"]
    miss = [str(x) for x in need if not x.exists()]
    if miss:
        sys.exit("OOD verisi eksik (uzun hesaplamadan ÖNCE kontrol):\n  " + "\n  ".join(miss)
                 + "\nÖnce çalıştır:  python tools/download_ood.py")
    run = a.run or (ARTIFACTS / "best_run.txt").read_text(encoding="utf-8").strip()
    state = torch.load(ARTIFACTS / run / "best.pt", map_location="cpu")
    device = torch.device("cpu")
    n_cls = len(state["class_names"])          # bu koşunun sınıf sayısı (eski 25'lik koşular da çalışsın)
    model = build_model(state["model"], n_cls, pretrained=False)
    model.load_state_dict(state["state_dict"])
    model.eval().to(device)
    tf = make_transforms(state["img_size"], train=False)

    name = state["model"]
    # --- Mahalanobis istatistikleri: SADECE eğitim kümesinden
    clean = build_clean_splits()
    keep = {k: [i for i in v if load_split(k)[1][i] < n_cls] for k, v in clean["keep"].items()}
    ds_tr = FoodDataset("train", keep["train"], tf)
    tr_imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in ds_tr.imgs]
    _, tr_f = logits_for_images(model, name, tr_imgs, tf, device)
    mu, prec = fit_gaussians(tr_f, np.asarray(ds_tr.labels))
    np.savez_compressed(ARTIFACTS / run / "ood_stats.npz", mu=mu.astype(np.float32),
                        prec=prec.astype(np.float32))
    del tr_imgs, tr_f

    def all_scores(lg, f):
        s_ = scores_from_logits(lg)
        s_["mahalanobis"] = mahalanobis_score(f, mu, prec)
        return s_

    # --- ID: doğrulama (eşik için) ve test (yanlış red oranı için)
    id_out = {}
    for key in ("val", "test"):
        ds = FoodDataset(key, keep[key], tf)
        imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in ds.imgs]
        lg, f = logits_for_images(model, name, imgs, tf, device)
        id_out[key] = (lg, f, np.asarray(ds.labels))
    id_val = all_scores(id_out["val"][0], id_out["val"][1])
    id_test = all_scores(id_out["test"][0], id_out["test"][1])
    y_test = id_out["test"][2]
    pred_test = id_out["test"][0].argmax(1)

    # --- OOD kümeleri: kalibrasyon yarısı / test yarısı
    ood = {}
    for nm in SOURCES:
        imgs = load_ood_images(nm, a.per_set)
        s_ = all_scores(*logits_for_images(model, name, imgs, tf, device))
        h = len(imgs) // 2
        ood[nm] = {"calib": {k: v[:h] for k, v in s_.items()},
                   "test": {k: v[h:] for k, v in s_.items()}}
        print(f"{nm}: {len(imgs)} görüntü", flush=True)

    # --- skor türü seçimi: kalibrasyon yarısında ortalama AUROC
    calib_auc = {m: float(np.mean([auroc(id_val[m], ood[n]["calib"][m]) for n in ood])) for m in SCORES}
    method = max(calib_auc, key=calib_auc.get)
    thr = float(np.quantile(id_val[method], 1 - a.retention))  # SADECE ID doğrulama

    res = {"run": run, "method": method, "threshold": thr, "retention_target": a.retention,
           "calib_auroc_by_method": calib_auc, "per_set": {}, "id_test": {}, "external_baklava": {}}

    # --- held-out OOD sonuçları (üç skor için de, şeffaflık)
    for n in ood:
        res["per_set"][n] = {
            m: {"auroc": auroc(id_val[m], ood[n]["test"][m]),
                "fpr_at_95tpr": fpr_at_tpr(id_val[m], ood[n]["test"][m]),
                "n": int(len(ood[n]["test"][m]))} for m in SCORES}
        res["per_set"][n]["rejected_at_threshold"] = float((ood[n]["test"][method] < thr).mean())
    res["per_set"]["_mean_auroc"] = {m: float(np.mean([res["per_set"][n][m]["auroc"] for n in ood]))
                                     for m in SCORES}

    # --- ID test: yanlış red ve seçici doğruluk
    acc_mask = id_test[method] >= thr
    correct = pred_test == y_test
    res["id_test"] = {
        "n": int(len(y_test)),
        "accuracy_all": float(correct.mean()),
        "false_reject_rate": float((~acc_mask).mean()),
        "selective_accuracy": float(correct[acc_mask].mean()) if acc_mask.any() else None,
        "coverage": float(acc_mask.mean()),
        "wrong_rejected": float((~acc_mask & ~correct).sum() / max(1, (~correct).sum())),
    }

    # --- ödünleşim tablosu: farklı kabul oranlarında (eşik hep ID doğrulamadan)
    bk_imgs = load_baklava(200)
    bl, bf_ = logits_for_images(model, name, bk_imgs, tf, device)
    bk_sc = all_scores(bl, bf_)[method]
    res["tradeoff"] = {}
    for r in (0.95, 0.90, 0.80, 0.70):
        t_ = float(np.quantile(id_val[method], 1 - r))
        m_ = id_test[method] >= t_
        res["tradeoff"][f"{r:.2f}"] = {
            "threshold": t_,
            "id_test_false_reject": float((~m_).mean()),
            "id_test_selective_acc": float(correct[m_].mean()),
            "ood_rejected": {n: float((ood[n]["test"][method] < t_).mean()) for n in ood},
            "baklava_accepted": float((bk_sc >= t_).mean()),
        }

    # --- dış kontrol: farklı kaynaktan baklava
    bk, lg, sc = bk_imgs, bl, bk_sc
    bi = state["class_names"].index("Baklava")
    res["external_baklava"] = {
        "n": len(bk),
        "top1_is_baklava": float((lg.argmax(1) == bi).mean()),
        "accepted": float((sc >= thr).mean()),
        "accepted_and_correct": float(((sc >= thr) & (lg.argmax(1) == bi)).mean()),
    }

    (ARTIFACTS / run / "ood.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                               encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    log_note(f"OOD reddi ({run}): skor={method}, eşik={thr:.3f} (ID val %{a.retention*100:.0f} kabul). "
             f"Held-out ort. AUROC={res['per_set']['_mean_auroc'][method]:.3f}; "
             f"ID test yanlış-red={res['id_test']['false_reject_rate']:.3f}; "
             f"dış baklava kabul={res['external_baklava']['accepted']:.2f}")


if __name__ == "__main__":
    main()
