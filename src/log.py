"""Kayıt (log) yardımcıları: deney, karar ve geliştirme günlüğü.

Amaç: rapor/makale yazarken "neden, ne zaman, hangi sonuçla" sorularını
hatırlamaya çalışmadan dosyadan okuyabilmek.
"""
from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

from .config import LOGS

EXP_FIELDS = [
    "time", "run", "model", "img_size", "batch", "epochs_head", "epochs_ft",
    "lr_head", "lr_ft", "seed", "n_train", "n_val", "n_test",
    "val_acc", "val_macro_f1", "test_acc", "test_macro_f1", "test_mcc",
    "best_epoch", "minutes", "notes",
]


def _now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def log_experiment(row: dict, path: Path | None = None) -> None:
    path = path or (LOGS / "experiments.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    row = {"time": _now(), **row}
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EXP_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in EXP_FIELDS})


def log_decision(title: str, why: str, alternatives: str = "", path: Path | None = None) -> None:
    """decisions.md'ye 'karar + gerekçe + elenen alternatifler' ekler."""
    path = path or (LOGS / "decisions.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"\n### {_now()} — {title}\n- **Gerekçe:** {why}\n")
        if alternatives:
            f.write(f"- **Elenen alternatifler:** {alternatives}\n")


def log_note(text: str, path: Path | None = None) -> None:
    """dev_log.md'ye serbest not ekler (GUI'deki 'Not ekle' de bunu kullanır)."""
    path = path or (LOGS / "dev_log.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"- {_now()} — {text}\n")
