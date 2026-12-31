"""Classical machine learning baselines on hand-crafted ECG features.

    python -m ml.ecg.train_classical --task super
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import batch_features
from .metrics import evaluate_probs, tune_thresholds
from .train import load_split


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="super", choices=["super", "rhythm"])
    ap.add_argument("--cache", type=Path, default=Path("data/ecg_cache"))
    ap.add_argument("--out", type=Path, default=Path("ml/runs"))
    args = ap.parse_args(argv)

    classes = json.loads((args.cache / "classes.json").read_text())
    names = classes["superclass" if args.task == "super" else "rhythm"]
    (Xtr, ytr), (Xva, yva), (Xte, yte), _ = load_split(args.cache, args.task)

    feat_file = args.cache / f"features_{args.task}.npz"
    if feat_file.exists():
        f = np.load(feat_file)
        Ftr, Fva, Fte = f["tr"], f["va"], f["te"]
    else:
        t0 = time.time()
        Ftr, Fva, Fte = batch_features(Xtr), batch_features(Xva), batch_features(Xte)
        np.savez_compressed(feat_file, tr=Ftr, va=Fva, te=Fte)
        print(f"features {Ftr.shape} in {time.time() - t0:.0f}s")
    Ftr, Fva, Fte = (np.nan_to_num(a) for a in (Ftr, Fva, Fte))

    candidates = {
        "logreg": make_pipeline(StandardScaler(), OneVsRestClassifier(
            LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"))),
        "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, n_jobs=4,
                                                class_weight="balanced_subsample", random_state=0),
        "gradient_boosting": OneVsRestClassifier(HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)),
    }
    for name, clf in candidates.items():
        t0 = time.time()
        clf.fit(Ftr, ytr.astype(int))
        prob = lambda F: (np.stack([p[:, 1] for p in clf.predict_proba(F)], 1)
                          if isinstance(clf.predict_proba(F), list) else clf.predict_proba(F))
        p_val, p_te = prob(Fva), prob(Fte)
        thr = tune_thresholds(yva, p_val)
        m = evaluate_probs(yte, p_te, names, thr)
        tag = f"{args.task}_{name}_all"
        d = args.out / tag
        d.mkdir(parents=True, exist_ok=True)
        res = {"tag": tag, "model": name, "task": args.task, "leads": "all", "family": "classical ML",
               "n_features": int(Ftr.shape[1]), "train_minutes": (time.time() - t0) / 60,
               "classes": names, "thresholds": thr.tolist(),
               "val_macro_auc": evaluate_probs(yva, p_val, names)["macro_auc"], "test": m}
        (d / "result.json").write_text(json.dumps(res, indent=2))
        np.savez_compressed(d / "test_preds.npz", y=yte, p=p_te)
        joblib.dump(clf, d / "model.joblib")
        print(f"[{tag}] TEST macro AUC {m['macro_auc']:.4f} macro F1 {m['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
