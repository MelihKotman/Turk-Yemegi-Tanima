"""Eğitim: 2 aşamalı transfer learning.

Aşama 1: omurga dondurulur, yalnızca yeni kafa eğitilir (rastgele başlatılmış
         kafanın gradyanları önceden eğitilmiş özellikleri bozmasın).
Aşama 2: tüm ağ daha küçük öğrenme oranıyla ince ayar yapılır.
Model seçimi (en iyi epoch, erken durdurma) yalnızca DOĞRULAMA kümesinde
yapılır; test kümesine eğitim sonunda bir kez bakılır.

Kullanım:
    python -m src.train --run effb0_s42
    python -m src.train --run r18_s1 --model resnet18 --seed 1
    python -m src.train --run smoke --quick
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .config import ARTIFACTS, CLASS_NAMES, MODEL_CHOICES, NUM_CLASSES, Config
from .data import FoodDataset, build_clean_splits, class_counts, load_split, make_transforms
from .evaluate import bootstrap_ci, compute_metrics, plot_confusion, predict_loader
from .log import log_experiment
from .model import build_model, count_params, set_backbone_trainable


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _epoch(model, loader, criterion, device, optimizer=None, backbone_eval=False):
    train = optimizer is not None
    model.train(train)
    if train and backbone_eval:           # dondurulmuş omurgada BN istatistikleri sabit kalsın
        for n, m in model.named_children():
            if n not in ("fc", "classifier"):
                m.eval()
    tot, n_ok, n = 0.0, 0, 0
    ys, ps = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = criterion(logits, y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        tot += loss.item() * len(y)
        pred = logits.argmax(1)
        n_ok += (pred == y).sum().item()
        n += len(y)
        ys.append(y.cpu().numpy())
        ps.append(pred.cpu().numpy())
    y_all, p_all = np.concatenate(ys), np.concatenate(ps)
    return {"loss": tot / n, "acc": n_ok / n,
            "macro_f1": float(f1_score(y_all, p_all, average="macro", zero_division=0))}


def train(cfg: Config, run: str, notes: str = "") -> dict:
    t0 = time.time()
    set_seed(cfg.seed)
    device = pick_device()
    out_dir = ARTIFACTS / run
    out_dir.mkdir(parents=True, exist_ok=True)

    split = build_clean_splits(cfg.max_hamming)
    keep = split["keep"]
    tr_idx, va_idx, te_idx = keep["train"], keep["val"], keep["test"]
    if cfg.quick:                                  # duman testi için küçük alt küme
        rng = np.random.default_rng(0)
        tr_idx = sorted(rng.choice(tr_idx, 480, replace=False).tolist())
        va_idx, te_idx = va_idx[:160], te_idx[:160]
        cfg.img_size, cfg.epochs_head, cfg.epochs_ft, cfg.num_workers = 128, 1, 1, 0

    extra = None
    if cfg.extra_dir and not cfg.quick:
        from .extra import load_extra
        ei, el, rep = load_extra(cfg.extra_dir, cfg.max_hamming)
        print("ekstra veri:", {k: v for k, v in rep.items() if k != "per_class"}, flush=True)
        extra = (ei, el)
    tr = FoodDataset("train", tr_idx, make_transforms(cfg.img_size, True), extra)
    va = FoodDataset("val", va_idx, make_transforms(cfg.img_size, False))
    te = FoodDataset("test", te_idx, make_transforms(cfg.img_size, False))
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    dl_tr = DataLoader(tr, shuffle=True, drop_last=True, **kw)
    dl_va = DataLoader(va, **kw)
    dl_te = DataLoader(te, **kw)

    counts = class_counts(tr.labels, NUM_CLASSES)
    weights = None
    if cfg.class_weighted_loss:
        w = counts.sum() / (NUM_CLASSES * np.maximum(counts, 1))
        weights = torch.tensor(w, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg.label_smoothing)

    model = build_model(cfg.model, NUM_CLASSES, cfg.pretrained).to(device)
    history, best = [], {"f1": -1.0, "epoch": -1}
    ckpt = out_dir / "best.pt"

    def save_if_best(ep, val):
        if val["macro_f1"] > best["f1"]:
            best.update(f1=val["macro_f1"], epoch=ep)
            torch.save({"state_dict": model.state_dict(), "model": cfg.model,
                        "img_size": cfg.img_size, "class_names": CLASS_NAMES,
                        "cfg": asdict(cfg)}, ckpt)
            return True
        return False

    # ---- Aşama 1: yalnızca kafa
    set_backbone_trainable(model, cfg.model, False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.lr_head, weight_decay=cfg.weight_decay)
    ep = 0
    for _ in range(cfg.epochs_head):
        ep += 1
        trm = _epoch(model, dl_tr, criterion, device, opt, backbone_eval=True)
        vam = _epoch(model, dl_va, criterion, device)
        history.append({"epoch": ep, "phase": "head", **{f"train_{k}": v for k, v in trm.items()},
                        **{f"val_{k}": v for k, v in vam.items()}})
        save_if_best(ep, vam)
        print(f"[head {ep}] tr_acc={trm['acc']:.3f} val_acc={vam['acc']:.3f} val_f1={vam['macro_f1']:.3f}")

    # ---- Aşama 2: tüm ağ
    set_backbone_trainable(model, cfg.model, True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr_ft, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs_ft, 1))
    bad = 0
    for _ in range(cfg.epochs_ft):
        ep += 1
        trm = _epoch(model, dl_tr, criterion, device, opt)
        vam = _epoch(model, dl_va, criterion, device)
        sched.step()
        history.append({"epoch": ep, "phase": "finetune", **{f"train_{k}": v for k, v in trm.items()},
                        **{f"val_{k}": v for k, v in vam.items()}})
        bad = 0 if save_if_best(ep, vam) else bad + 1
        print(f"[ft {ep}] tr_acc={trm['acc']:.3f} val_acc={vam['acc']:.3f} val_f1={vam['macro_f1']:.3f}")
        if bad >= cfg.patience:
            print("erken durdurma")
            break

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    # ---- Değerlendirme: en iyi doğrulama epoch'u; test'e bir kez bakılır
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["state_dict"])
    yv, pv = predict_loader(model, dl_va, device)
    yt, pt = predict_loader(model, dl_te, device)
    mv, mt = compute_metrics(yv, pv, CLASS_NAMES), compute_metrics(yt, pt, CLASS_NAMES)
    ci = bootstrap_ci(yt, pt)
    total, _ = count_params(model)
    np.savez_compressed(out_dir / "test_preds.npz", y=yt, probs=pt)
    plot_confusion(mt["confusion_matrix"], CLASS_NAMES, out_dir / "confusion_matrix.png")
    result = {"run": run, "cfg": asdict(cfg), "best_epoch": best["epoch"], "params": total,
              "n_train": len(tr), "n_val": len(va), "n_test": len(te),
              "val": {k: v for k, v in mv.items() if k not in ("confusion_matrix",)},
              "test": mt, "test_ci": ci, "dedup": split["report"],
              "device": str(device), "minutes": round((time.time() - t0) / 60, 2)}
    (out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    log_experiment({"run": run, "model": cfg.model, "img_size": cfg.img_size, "batch": cfg.batch_size,
                    "epochs_head": cfg.epochs_head, "epochs_ft": cfg.epochs_ft, "lr_head": cfg.lr_head,
                    "lr_ft": cfg.lr_ft, "seed": cfg.seed, "n_train": len(tr), "n_val": len(va),
                    "n_test": len(te), "val_acc": round(mv["accuracy"], 4),
                    "val_macro_f1": round(mv["macro_f1"], 4), "test_acc": round(mt["accuracy"], 4),
                    "test_macro_f1": round(mt["macro_f1"], 4), "test_mcc": round(mt["mcc"], 4),
                    "best_epoch": best["epoch"], "minutes": result["minutes"],
                    "notes": ("QUICK/duman testi; " if cfg.quick else "") + notes})
    if not cfg.quick:
        (ARTIFACTS / "best_run.txt").write_text(run, encoding="utf-8")
    print(f"TEST acc={mt['accuracy']:.4f} macroF1={mt['macro_f1']:.4f} MCC={mt['mcc']:.4f} "
          f"CI(acc)={ci['accuracy_ci']}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default=Config.model, choices=MODEL_CHOICES)
    ap.add_argument("--seed", type=int, default=Config.seed)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--epochs-head", type=int, default=None)
    ap.add_argument("--epochs-ft", type=int, default=None)
    ap.add_argument("--lr-ft", type=float, default=None)
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="ablasyon: rastgele başlangıç")
    ap.add_argument("--extra-dir", default=None, help="kendi fotoğrafların (data/extra/<Sınıf>/*.jpg)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    # sade CNN sıfırdan eğitilir: kafa-only aşaması yok, daha çok epoch, daha yüksek öğrenme hızı
    scratch = a.model == "simple_cnn"
    d = dict(img_size=160, batch_size=64, epochs_head=0, epochs_ft=40, lr_ft=2e-3, patience=8) if scratch else {}
    pick = lambda v, k: v if v is not None else d.get(k, getattr(Config, k))
    cfg = Config(model=a.model, seed=a.seed, img_size=pick(a.img_size, "img_size"),
                 batch_size=pick(a.batch_size, "batch_size"),
                 epochs_head=pick(a.epochs_head, "epochs_head"), epochs_ft=pick(a.epochs_ft, "epochs_ft"),
                 lr_ft=pick(a.lr_ft, "lr_ft"), patience=d.get("patience", Config.patience),
                 class_weighted_loss=not a.no_class_weights, pretrained=not (a.no_pretrained or scratch),
                 quick=a.quick, extra_dir=a.extra_dir)
    train(cfg, a.run, a.notes)


if __name__ == "__main__":
    main()
