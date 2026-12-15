"""Koşuları karşılaştır: çoklu tohum özeti ve McNemar testi.

    python -m src.compare summary effb0_s1 effb0_s2 effb0_s3
    python -m src.compare mcnemar effb0_s1 r18_s1
"""
from __future__ import annotations

import json
import sys

import numpy as np

from .config import ARTIFACTS
from .evaluate import mcnemar_exact


def _metrics(run):
    return json.loads((ARTIFACTS / run / "metrics.json").read_text(encoding="utf-8"))


def summary(runs):
    keys = ["accuracy", "macro_f1", "mcc", "top3_accuracy", "ece"]
    rows = [_metrics(r)["test"] for r in runs]
    print(f"{len(runs)} koşu: " + ", ".join(runs))
    for k in keys:
        v = np.array([r[k] for r in rows])
        sd = v.std(ddof=1) if len(v) > 1 else float("nan")
        print(f"  {k:14s} {v.mean():.4f} ± {sd:.4f}")


def mcnemar(a, b):
    da = np.load(ARTIFACTS / a / "test_preds.npz")
    db = np.load(ARTIFACTS / b / "test_preds.npz")
    assert (da["y"] == db["y"]).all(), "Test kümeleri farklı"
    r = mcnemar_exact(da["y"], da["probs"], db["probs"])
    print(f"{a} vs {b}: yalnız-{a}-doğru={r['only_a_correct']}, "
          f"yalnız-{b}-doğru={r['only_b_correct']}, p={r['p_value']:.4g}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        raise SystemExit(1)
    cmd, args = sys.argv[1], sys.argv[2:]
    summary(args) if cmd == "summary" else mcnemar(*args[:2])
