"""Multi-label metrics for ECG classification."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, roc_auc_score)


def tune_thresholds(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Pick, per class, the threshold that maximises F1 on the validation set."""
    grid = np.linspace(0.05, 0.95, 91)
    best = np.full(y.shape[1], 0.5)
    for c in range(y.shape[1]):
        if y[:, c].sum() == 0:
            continue
        scores = [f1_score(y[:, c], p[:, c] >= t, zero_division=0) for t in grid]
        best[c] = grid[int(np.argmax(scores))]
    return best


def evaluate_probs(y: np.ndarray, p: np.ndarray, classes, thresholds=None) -> dict:
    thresholds = np.full(y.shape[1], 0.5) if thresholds is None else np.asarray(thresholds)
    pred = p >= thresholds
    per_class = {}
    aucs = []
    for c, name in enumerate(classes):
        yc, pc, dc = y[:, c], p[:, c], pred[:, c]
        n_pos = int(yc.sum())
        auc = float(roc_auc_score(yc, pc)) if 0 < n_pos < len(yc) else float("nan")
        if not np.isnan(auc):
            aucs.append(auc)
        tp = int((dc & (yc == 1)).sum())
        tn = int((~dc & (yc == 0)).sum())
        fp = int((dc & (yc == 0)).sum())
        fn = int((~dc & (yc == 1)).sum())
        per_class[name] = {
            "n_pos": n_pos, "auc": auc,
            "ap": float(average_precision_score(yc, pc)) if n_pos else float("nan"),
            "f1": float(f1_score(yc, dc, zero_division=0)),
            "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "ppv": tp / max(tp + fp, 1), "threshold": float(thresholds[c]),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        }
    return {
        "macro_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "exact_match": float((pred == (y == 1)).all(1).mean()),
        "per_class": per_class,
    }
