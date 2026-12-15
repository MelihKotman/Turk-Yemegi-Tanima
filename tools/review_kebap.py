"""Eski "Kebap" sınıfındaki Adana / İskender / Döner görüntülerini bulur.

TurkishFoods-25'in "Kebap" klasörü karışık (Adana, şiş, döner dürüm). Genişletmeden sonra aynı
fotoğraf türü iki farklı etikete sahip olur. Bu araç, 34 sınıflı eğitilmiş bir modelle
EĞİTİM kümesindeki Kebap görüntülerine bakar; model yeni üç sınıftan birini yüksek güvenle
söylüyorsa "şüpheli" işaretler.

Kullanım (önce 34 sınıflı bir koşu eğitilmiş olmalı):
    python -m tools.review_kebap effb0_s42                # sadece rapor + kontak sayfaları
    python -m tools.review_kebap effb0_s42 --apply        # şüphelileri eğitimden ÇIKAR
    python -m tools.review_kebap effb0_s42 --apply --relabel   # şüphelileri modelin sınıfına ata

Kurallar: val/test'e dokunulmaz (model tahminiyle test etiketi değiştirmek sızıntıdır).
Kontak sayfalarına bakıp kararı sen ver: artifacts/<koşu>/kebap_review/*.jpg
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from src.config import ALL_CLASS_NAMES, ARTIFACTS  # noqa: E402
from src.data import FIXES, build_clean_splits, load_split, make_transforms  # noqa: E402
from src.log import log_decision, log_note  # noqa: E402
from src.model import build_model  # noqa: E402
from src.ood import logits_for_images  # noqa: E402

TARGETS = ("Adana Kebap", "İskender", "Döner")


def sheet(imgs: list[Image.Image], ids: list[int], probs: list[float], path: Path, cols=6, w=200):
    rows = (len(imgs) + cols - 1) // cols
    out = Image.new("RGB", (cols * w, rows * (w + 18)), "white")
    d = ImageDraw.Draw(out)
    for k, (im, i, p) in enumerate(zip(imgs, ids, probs)):
        x, y = (k % cols) * w, (k // cols) * (w + 18)
        out.paste(im.resize((w, w)), (x, y))
        d.text((x + 4, y + w + 3), f"#{i}  p={p:.2f}", fill="black")
    out.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--min-prob", type=float, default=0.80)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--relabel", action="store_true")
    a = ap.parse_args()

    state = torch.load(ARTIFACTS / a.run / "best.pt", map_location="cpu")
    names = state["class_names"]
    if len(names) <= 25:
        sys.exit("Bu koşu 25 sınıflı; önce genişletilmiş (34 sınıflı) bir model eğit.")
    model = build_model(state["model"], len(names), pretrained=False)
    model.load_state_dict(state["state_dict"]); model.eval()
    tf = make_transforms(state["img_size"], train=False)

    imgs_b, labels = load_split("train")
    kebap = names.index("Kebap")
    keep = set(build_clean_splits()["keep"]["train"])
    idx = [i for i in np.where(labels == kebap)[0] if i in keep]
    ims = [Image.open(io.BytesIO(imgs_b[i])).convert("RGB") for i in idx]
    lg, _ = logits_for_images(model, state["model"], ims, tf, torch.device("cpu"))
    pr = torch.softmax(torch.from_numpy(lg), 1).numpy()
    tid = [names.index(t) for t in TARGETS]

    out_dir = ARTIFACTS / a.run / "kebap_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    flagged, summary = {}, {}
    for t, c in zip(TARGETS, tid):
        sel = [k for k in range(len(idx)) if pr[k].argmax() == c and pr[k, c] >= a.min_prob]
        summary[t] = len(sel)
        for k in sel:
            flagged[int(idx[k])] = c
        if sel:
            sel = sorted(sel, key=lambda k: -pr[k, c])[:120]
            sheet([ims[k] for k in sel], [int(idx[k]) for k in sel], [float(pr[k, c]) for k in sel],
                  out_dir / f"{t.replace(' ', '_')}.jpg")
    kept_kebap = int(sum(1 for k in range(len(idx)) if int(idx[k]) not in flagged))
    rep = {"run": a.run, "kebap_train_images": len(idx), "min_prob": a.min_prob, "flagged": summary,
           "flagged_total": len(flagged), "remaining_kebap": kept_kebap}
    (out_dir / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    print("Kontak sayfaları:", out_dir)

    if a.apply:
        fx = json.loads(FIXES.read_text(encoding="utf-8")) if FIXES.exists() else {"drop": [], "relabel": {}}
        if a.relabel:
            fx["relabel"].update({str(i): int(c) for i, c in flagged.items()})
        else:
            fx["drop"] = sorted(set(fx["drop"]) | set(flagged))
        FIXES.write_text(json.dumps(fx), encoding="utf-8")
        mode = "yeni sınıfa atandı" if a.relabel else "eğitimden çıkarıldı"
        log_decision("Eski 'Kebap' sınıfında etiket çakışması giderildi",
                     f"{len(flagged)} eğitim görüntüsü {mode} (model={a.run}, p>={a.min_prob}). "
                     "Val/test dokunulmadı (model tahminiyle test etiketi değiştirmek sızıntı olur).",
                     "Hepsini elle etiketlemek (zaman); hiç temizlememek (aynı tür görüntü iki etiketle öğrenilirdi).")
        print("Uygulandı. Modeli yeniden eğit.")
    else:
        log_note(f"Kebap incelemesi ({a.run}): şüpheli {summary}, uygulanmadı.")


if __name__ == "__main__":
    main()
