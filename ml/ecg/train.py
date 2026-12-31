"""Train and evaluate one ECG model on PTB-XL.

Uses the official PTB-XL split: folds 1-8 train, fold 9 validation,
fold 10 test (folds are split by patient, so no person is in two sets).

    python -m ml.ecg.train --model seresnet1d --task super --epochs 30
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .metrics import evaluate_probs, tune_thresholds
from .models import build_model, count_params

LEAD_SETS = {
    "all": list(range(12)),
    "limb": [0, 1, 2, 3, 4, 5],          # I, II, III, aVR, aVL, aVF (6-lead devices)
    "lead1": [0],                         # lead I only (smartwatch-style)
    "lead2": [1],
}


class ECGDataset(Dataset):
    def __init__(self, X, y, mean, std, leads, augment=False):
        self.X, self.y = X, y
        self.mean, self.std = mean[leads], std[leads]
        self.leads, self.augment = leads, augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = (self.X[i][:, self.leads] - self.mean) / self.std       # (T, L)
        x = x.T.copy()                                             # (L, T)
        if self.augment:
            x = augment(x)
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(self.y[i])


def augment(x: np.ndarray, rng=np.random) -> np.ndarray:
    L, T = x.shape
    x = x * rng.uniform(0.85, 1.15, size=(L, 1))                    # gain change per lead
    t = np.arange(T) / 100.0
    wander = rng.uniform(0, 0.15) * np.sin(2 * np.pi * rng.uniform(0.05, 0.5) * t + rng.uniform(0, 6.28))
    x = x + wander                                                  # baseline wander (breathing)
    x = x + rng.normal(0, rng.uniform(0, 0.05), size=x.shape)       # electrode noise
    x = np.roll(x, rng.randint(-50, 51), axis=1)                    # time shift
    if L > 1 and rng.rand() < 0.2:                                  # a lead falls off
        x[rng.randint(L)] = 0.0
    return x


def load_split(cache: Path, task: str):
    d = np.load(cache / "ptbxl_100hz.npz")
    X, fold = d["X"], d["fold"]
    y = d["y_super"] if task == "super" else d["y_rhythm"]
    keep = y.sum(1) > 0                     # benchmark rule: drop records with no label for the task
    tr, va, te = (fold <= 8) & keep, (fold == 9) & keep, (fold == 10) & keep
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te]), d["ecg_id"][te]


@torch.no_grad()
def predict(model, loader):
    model.eval()
    out = []
    for xb, _ in loader:
        out.append(torch.sigmoid(model(xb)).numpy())
    return np.concatenate(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="seresnet1d")
    ap.add_argument("--task", default="super", choices=["super", "rhythm"])
    ap.add_argument("--leads", default="all", choices=list(LEAD_SETS))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--no-se", action="store_true")
    ap.add_argument("--no-attn", action="store_true")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache", type=Path, default=Path("data/ecg_cache"))
    ap.add_argument("--out", type=Path, default=Path("ml/runs"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    tag = args.tag or f"{args.task}_{args.model}_{args.leads}" + ("_noaug" if args.no_aug else "")
    run_dir = args.out / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    classes = json.loads((args.cache / "classes.json").read_text())
    class_names = classes["superclass" if args.task == "super" else "rhythm"]
    (Xtr, ytr), (Xva, yva), (Xte, yte), te_ids = load_split(args.cache, args.task)
    mean = Xtr.reshape(-1, 12).mean(0)
    std = Xtr.reshape(-1, 12).std(0) + 1e-6
    leads = LEAD_SETS[args.leads]

    dl = lambda X, y, aug, sh: DataLoader(ECGDataset(X, y, mean, std, leads, aug), batch_size=args.batch,
                                          shuffle=sh, num_workers=0)
    train_loader = dl(Xtr, ytr, not args.no_aug, True)
    val_loader, test_loader = dl(Xva, yva, False, False), dl(Xte, yte, False, False)

    extra = {}
    if args.model == "seresnet1d":
        extra = {"use_se": not args.no_se, "use_attn": not args.no_attn}
    model = build_model(args.model, n_leads=len(leads), n_classes=len(class_names), **extra)
    n_params = count_params(model)
    pos = ytr.mean(0)
    pos_weight = torch.tensor(np.clip((1 - pos) / np.maximum(pos, 1e-3), 1, 20) ** 0.5, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(train_loader), pct_start=0.25)
    print(f"[{tag}] params={n_params:,} train={len(Xtr)} val={len(Xva)} test={len(Xte)}", flush=True)

    history, best_auc, best_epoch, bad = [], -1.0, 0, 0
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(xb)
            n += len(xb)
        p_val = predict(model, val_loader)
        with torch.no_grad():
            val_loss = float(nn.functional.binary_cross_entropy(torch.tensor(p_val).clamp(1e-6, 1 - 1e-6),
                                                                 torch.tensor(yva)))
        m = evaluate_probs(yva, p_val, class_names)
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss,
                        "val_macro_auc": m["macro_auc"], "seconds": time.time() - t0})
        print(f"[{tag}] epoch {epoch:2d} loss {total / n:.4f} val_loss {val_loss:.4f} "
              f"val_auc {m['macro_auc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if m["macro_auc"] > best_auc:
            best_auc, best_epoch, bad = m["macro_auc"], epoch, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[{tag}] early stop at epoch {epoch}")
                break

    model.load_state_dict(torch.load(run_dir / "best.pt"))
    p_val, p_test = predict(model, val_loader), predict(model, test_loader)
    thresholds = tune_thresholds(yva, p_val)
    test_metrics = evaluate_probs(yte, p_test, class_names, thresholds)

    # inference speed on one 10 s ECG, CPU
    x1 = torch.randn(1, len(leads), 1000)
    model.eval()
    with torch.no_grad():
        for _ in range(3):
            model(x1)
        t0 = time.time()
        for _ in range(20):
            model(x1)
    ms = (time.time() - t0) / 20 * 1000

    result = {
        "tag": tag, "model": args.model, "task": args.task, "leads": args.leads,
        "augment": not args.no_aug, "se": not args.no_se, "attention": not args.no_attn,
        "params": n_params, "best_epoch": best_epoch, "epochs_run": len(history),
        "train_minutes": (time.time() - t_start) / 60, "cpu_ms_per_ecg": ms,
        "classes": class_names, "thresholds": thresholds.tolist(),
        "val_macro_auc": best_auc, "test": test_metrics, "history": history,
        "norm_mean": mean.tolist(), "norm_std": std.tolist(), "lead_idx": leads,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(run_dir / "test_preds.npz", y=yte, p=p_test, ecg_id=te_ids)
    print(f"[{tag}] TEST macro AUC {test_metrics['macro_auc']:.4f} macro F1 {test_metrics['macro_f1']:.4f}", flush=True)
    return result


if __name__ == "__main__":
    main()
