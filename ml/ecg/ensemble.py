"""Choose and build an ensemble of the trained ECG networks.

Every subset of the trained deep networks is scored on the VALIDATION fold
(fold 9) by macro AUC of the averaged probabilities. The best subset is then
evaluated once on the test fold (fold 10) and exported for the app.
    python -m ml.ecg.ensemble            (score subsets only)
    python -m ml.ecg.ensemble --export   (also install it into weights/ecg_superclass)
"""
import argparse
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.ecg.metrics import evaluate_probs, tune_thresholds
from ml.ecg.models import build_model
from ml.ecg.train import ECGDataset, load_split, predict

RUNS = Path("ml/runs")
MEMBERS = ["seresnet1d", "cnn1d", "resnet1d", "transformer", "bilstm"]


def run_preds(tag, Xva, yva, Xte, yte):
    d = RUNS / tag
    r = json.loads((d / "result.json").read_text())
    m = build_model(r["model"], n_leads=len(r["lead_idx"]), n_classes=len(r["classes"]))
    m.load_state_dict(torch.load(d / "best.pt", map_location="cpu"))
    mean, std = np.asarray(r["norm_mean"], np.float32), np.asarray(r["norm_std"], np.float32)
    mk = lambda X, y: DataLoader(ECGDataset(X, y, mean, std, r["lead_idx"], False), batch_size=256)
    return r, predict(m, mk(Xva, yva)), predict(m, mk(Xte, yte))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="super")
    ap.add_argument("--export", action="store_true", help="copy the chosen ensemble to weights/ecg_<task>")
    args = ap.parse_args()
    torch.set_num_threads(2)
    _, (Xva, yva), (Xte, yte), te_ids = load_split(Path("data/ecg_cache"), args.task)
    tags = [f"{args.task}_{m}_all" for m in MEMBERS if (RUNS / f"{args.task}_{m}_all" / "result.json").exists()]
    preds = {t: run_preds(t, Xva, yva, Xte, yte) for t in tags}
    classes = preds[tags[0]][0]["classes"]
    rows = []
    for k in range(1, len(tags) + 1):
        for sub in itertools.combinations(tags, k):
            pv = np.mean([preds[t][1] for t in sub], 0)
            rows.append((evaluate_probs(yva, pv, classes)["macro_auc"], sub))
    rows.sort(key=lambda r: -r[0])
    for auc, sub in rows[:8]:
        print(f"val {auc:.4f}  {' + '.join(s.split('_')[1] for s in sub)}")
    best = rows[0][1]
    pv = np.mean([preds[t][1] for t in best], 0)
    pt = np.mean([preds[t][2] for t in best], 0)
    thr = tune_thresholds(yva, pv)
    test = evaluate_probs(yte, pt, classes, thr)
    print(f"chosen {best}: test macro AUC {test['macro_auc']:.4f} macro F1 {test['macro_f1']:.4f}")

    tag = f"{args.task}_ensemble"
    run = RUNS / tag
    run.mkdir(parents=True, exist_ok=True)
    res = {"tag": tag, "model": "ensemble", "family": "deep learning ensemble", "task": args.task,
           "members": [t for t in best], "classes": classes, "thresholds": thr.tolist(),
           "params": int(sum(preds[t][0]["params"] for t in best)),
           "cpu_ms_per_ecg": float(sum(preds[t][0]["cpu_ms_per_ecg"] for t in best)),
           "val_macro_auc": rows[0][0], "test": test,
           "subsets_on_validation": [{"members": [s.split("_")[1] for s in sub], "val_macro_auc": a} for a, sub in rows]}
    (run / "result.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(run / "test_preds.npz", y=yte, p=pt, ecg_id=te_ids)

    if args.export:
        args.out = Path("weights") / ("ecg_superclass" if args.task == "super" else "ecg_rhythm")
        for old in ("members", "best.pt", "result.json"):        # only files this script / export_model write
            q = args.out / old
            if q.is_dir():
                shutil.rmtree(q)
            elif q.exists():
                q.unlink()
        for t in best:
            (args.out / "members" / t).mkdir(parents=True, exist_ok=True)
            shutil.copy(RUNS / t / "best.pt", args.out / "members" / t / "best.pt")
            r = {k: v for k, v in preds[t][0].items() if k != "history"}
            (args.out / "members" / t / "result.json").write_text(json.dumps(r, indent=1))
        (args.out / "result.json").write_text(json.dumps({k: v for k, v in res.items() if k != "subsets_on_validation"}, indent=1))
        print("exported to", args.out)


if __name__ == "__main__":
    main()
