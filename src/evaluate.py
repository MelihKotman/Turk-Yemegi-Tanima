"""Metrikler ve istatistiksel değerlendirme.

Sınıflandırma için: doğruluk, makro/ağırlıklı precision-recall-F1, MCC,
top-3 doğruluk, karışıklık matrisi, bootstrap güven aralığı, ECE
(kalibrasyon) ve iki model arası McNemar testi.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support)


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device))
        ps.append(torch.softmax(logits, 1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def ece_score(y, probs, bins: int = 15) -> float:
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def compute_metrics(y, probs, class_names) -> dict:
    pred = probs.argmax(1)
    p, r, f, s = precision_recall_fscore_support(
        y, pred, labels=range(len(class_names)), zero_division=0)
    top3 = np.mean([yy in np.argsort(-pp)[:3] for yy, pp in zip(y, probs)])
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "top3_accuracy": float(top3),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "ece": ece_score(y, probs),
        "per_class": {
            class_names[i]: {"precision": float(p[i]), "recall": float(r[i]),
                             "f1": float(f[i]), "support": int(s[i])}
            for i in range(len(class_names))
        },
        "confusion_matrix": confusion_matrix(
            y, pred, labels=range(len(class_names))).tolist(),
    }


def bootstrap_ci(y, probs, n: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Test kümesi üzerinde yeniden örnekleme ile %95 güven aralıkları."""
    rng = np.random.default_rng(seed)
    pred = probs.argmax(1)
    accs, f1s = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        accs.append(accuracy_score(y[idx], pred[idx]))
        f1s.append(f1_score(y[idx], pred[idx], average="macro", zero_division=0))
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {"accuracy_ci": [float(v) for v in np.percentile(accs, q)],
            "macro_f1_ci": [float(v) for v in np.percentile(f1s, q)]}


def mcnemar_exact(y, probs_a, probs_b) -> dict:
    """Aynı test kümesinde iki modelin hata dağılımı farkı (tam iki yönlü)."""
    a_ok = probs_a.argmax(1) == y
    b_ok = probs_b.argmax(1) == y
    b01 = int(np.sum(a_ok & ~b_ok))   # yalnızca A doğru
    c10 = int(np.sum(~a_ok & b_ok))   # yalnızca B doğru
    n = b01 + c10
    p = 1.0 if n == 0 else float(binomtest(min(b01, c10), n, 0.5).pvalue)
    return {"only_a_correct": b01, "only_b_correct": c10, "p_value": p}


def plot_confusion(cm, class_names, path, normalize: bool = True) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm, dtype=float)
    if normalize:
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm, cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=75, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title("Karışıklık matrisi (satır-normalize)" if normalize else "Karışıklık matrisi")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
