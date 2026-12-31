"""Collect every evaluation result into reports/validation.json and reports/figures/*.png.

The Models page of the app and the final report both read these files, so all
numbers shown anywhere come from the runs in ml/runs/.
    python -m ml.build_validation_report
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "ml" / "runs"
OUT = ROOT / "reports"
FIG = OUT / "figures"

NAMES = {"ensemble": "Ensemble (4 networks, chosen on validation)", "seresnet1d": "SE-ResNet1D (ours)", "resnet1d": "ResNet1D", "cnn1d": "1D CNN", "bilstm": "BiLSTM",
         "transformer": "CNN + Transformer", "logreg": "Logistic regression", "rf": "Random forest", "random_forest": "Random forest", "gradient_boosting": "Gradient boosting",
         "hgb": "Gradient boosting"}
ABL = {"ablation_full": "Full model", "ablation_noaug": "No data augmentation", "ablation_nose": "No SE attention",
       "ablation_limb6": "6 limb leads only", "ablation_lead1": "Lead I only (smartwatch-like)"}
DEPLOYED = json.loads((ROOT / "weights" / "ecg_superclass" / "result.json").read_text())["tag"] \
    if (ROOT / "weights" / "ecg_superclass" / "result.json").exists() else "super_seresnet1d_all"

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def save(fig, name, title, figs):
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)
    figs.append({"file": name, "title": title})


def ecg_section(figs):
    rows = []
    for d in sorted(RUNS.glob("super_*")):
        r = load(d / "result.json")
        if not r or "test" not in r:
            continue
        rows.append({"tag": d.name, "name": NAMES.get(r["model"], r["model"]),
                     "family": r.get("family", "deep learning"), "params": r.get("params"),
                     "macro_auc": r["test"]["macro_auc"], "macro_f1": r["test"]["macro_f1"],
                     "per_class_auc": {k: v["auc"] for k, v in r["test"]["per_class"].items()},
                     "cpu_ms": r.get("cpu_ms_per_ecg"), "deployed": d.name == DEPLOYED, "classes": r["classes"],
                     "best_epoch": r.get("best_epoch"), "epochs_run": r.get("epochs_run")})
    if not rows:
        return None, None
    rows.sort(key=lambda m: -m["macro_auc"])
    dep = load(RUNS / DEPLOYED / "result.json")
    deployed = {"per_class": dep["test"]["per_class"], "thresholds": dep["thresholds"]} if dep else None
    n_test = None
    if (RUNS / DEPLOYED / "test_preds.npz").exists():
        z = np.load(RUNS / DEPLOYED / "test_preds.npz")
        n_test = int(len(z["y"]))
        fig, ax = plt.subplots(figsize=(7, 2.8))
        for c, name in enumerate(dep["classes"]):
            f, t, _ = roc_curve(z["y"][:, c], z["p"][:, c])
            ax.plot(f, t, lw=1.4, label=f"{name} (AUC {dep['test']['per_class'][name]['auc']:.3f})")
        ax.plot([0, 1], [0, 1], ls=":", c="grey", lw=0.8)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("Sensitivity"); ax.set_aspect("equal"); ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.05, 0.5))
        save(fig, "ecg_roc.png", f"ECG model in the app ({NAMES.get(dep['model'], dep['model'])}): ROC curves on the PTB-XL test fold", figs)
    hist = load(RUNS / "super_seresnet1d_all" / "result.json")
    if hist and hist.get("history"):
        h = hist["history"]
        fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
        ep = [x["epoch"] for x in h]
        ax[0].plot(ep, [x["train_loss"] for x in h], label="train"); ax[0].plot(ep, [x["val_loss"] for x in h], label="validation")
        ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss"); ax[0].legend(frameon=False)
        ax[1].plot(ep, [x["val_macro_auc"] for x in h], c="C2"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Validation macro AUC")
        save(fig, "ecg_training.png", "SE-ResNet1D training curves (early stopping keeps the best validation epoch)", figs)
    return {"n_test": n_test, "classes": rows[0]["classes"], "models": rows}, deployed


def ablation_section():
    base = load(RUNS / "ablation_full" / "result.json")
    out = []
    for tag, name in ABL.items():
        r = load(RUNS / tag / "result.json")
        if not r:
            continue
        auc = r["test"]["macro_auc"]
        out.append({"tag": tag, "name": name, "macro_auc": auc,
                    "delta": None if tag == "ablation_full" or not base else auc - base["test"]["macro_auc"]})
    return out or None


def rhythm_section():
    r = load(RUNS / "rhythm_seresnet1d_all" / "result.json")
    if not r:
        return None
    pc = r["test"]["per_class"]
    rows = [["Macro AUC", f"{r['test']['macro_auc']:.3f}"]]
    rows += [[k, f"AUC {v['auc']:.3f}, sens {v['sensitivity']:.2f}, spec {v['specificity']:.2f} (n={v['n_pos']})"]
             for k, v in pc.items() if v["n_pos"] >= 5]
    return {"title": "ECG rhythm model (PTB-XL test fold)", "rows": rows,
            "note": "Rhythm classes with fewer than 5 test cases are not shown."}


def delineation_section(figs):
    r = load(RUNS / "ecg_delineation" / "result.json")
    if not r:
        return None
    s = r["summary"]["heldout_101_200"]
    rows = []
    for k, lab in (("pr_ms", "PR"), ("qrs_ms", "QRS"), ("qt_ms", "QT")):
        o, n = s["ours"][k], s["neurokit"][k]
        rows.append([f"{lab} interval", f"MAE {o['mae_ms']} ms, bias {o['mean_error_ms']:+} ms, {o['within_20ms_pct']}% within 20 ms "
                                        f"(NeuroKit2: MAE {n['mae_ms']} ms)"])
    fig, axs = plt.subplots(1, 3, figsize=(8, 2.6))
    for ax, (k, lab) in zip(axs, (("pr_ms", "PR"), ("qrs_ms", "QRS"), ("qt_ms", "QT"))):
        pts = [(rec["expert"][k], rec["ours"].get(k)) for rec in r["records"] if rec["record"] > 100
               and rec["expert"][k] is not None and rec["ours"].get(k) is not None]
        if not pts:
            continue
        e, o = np.array(pts, dtype=float).T
        m, d = (e + o) / 2, o - e
        lim = 80
        out = np.abs(d) > lim
        ax.scatter(m[~out], d[~out], s=8, alpha=0.6)
        ax.scatter(m[out], np.clip(d[out], -lim, lim), s=14, marker="^", c="C3", alpha=0.8)
        ax.set_ylim(-lim - 8, lim + 8)
        for y, ls in ((d.mean(), "-"), (d.mean() + 1.96 * d.std(), "--"), (d.mean() - 1.96 * d.std(), "--")):
            ax.axhline(y, ls=ls, c="grey", lw=0.8)
        ax.set_title(lab); ax.set_xlabel("Mean of expert and app (ms)")
    axs[0].set_ylabel("App minus expert (ms)")
    fig.text(0.01, 0.01, "Lines: mean and 95% limits of agreement. Red triangles: outside +/-80 ms (drawn at the edge).", fontsize=7, color="grey")
    save(fig, "delineation_bland_altman.png", "PR / QRS / QT agreement with cardiologists (LUDB records 101-200)", figs)
    return {"title": "ECG intervals vs cardiologists (LUDB, 100 held-out ECGs)", "rows": rows,
            "note": "Thresholds were tuned on LUDB records 1-100 only. Expert value = earliest onset / latest offset over 12 leads."}


def ct_section(figs):
    r = load(RUNS / "ct_spleen" / "result.json")
    if not r:
        return None
    s = r["summary"]
    cases = r["cases"]
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.8))
    ve = [c["vol_expert_ml"] for c in cases]; va = [c["vol_ai_ml"] for c in cases]
    axs[0].scatter(ve, va, s=12); lim = [0, max(ve + va) * 1.05]
    axs[0].plot(lim, lim, ls=":", c="grey"); axs[0].set_xlabel("Expert volume (mL)"); axs[0].set_ylabel("App volume (mL)")
    axs[0].set_title("Spleen volume")
    dsc = sorted(c["dice"] for c in cases)
    axs[1].bar(range(len(dsc)), dsc, color="C0"); axs[1].set_ylim(0.8, 1.0)
    axs[1].set_xlabel("CT scan (sorted)"); axs[1].set_ylabel("Dice"); axs[1].set_title("Overlap with expert outline")
    save(fig, "ct_spleen.png", "CT spleen: app vs expert outline (MSD Task09)", figs)
    return {"title": f"CT organ outline vs expert (MSD spleen, {s['n']} CT scans)",
            "rows": [["Dice, mean", f"{s['dice_mean']:.3f}"], ["Dice, median / lowest", f"{s['dice_median']:.3f} / {s['dice_min']:.3f}"],
                     ["Volume error, mean", f"{s['volume_mae_ml']:.1f} mL"],
                     ["Volume correlation", f"{s['volume_corr']:.3f}" if s.get("volume_corr") else "-"],
                     ["Time per scan (CPU)", f"{s['mean_seconds']:.0f} s"]],
            "note": "TotalSegmentator (pretrained, fast mode) was not trained on these expert outlines."}


def xray_section(figs):
    r = load(RUNS / "xray_eval" / "result.json")
    if not r:
        return None
    g, p, a = r["quality_gate"], r["pneumonia"], r["anatomy"]
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    ax[0].plot(p["roc"]["fpr"], p["roc"]["tpr"]); ax[0].plot([0, 1], [0, 1], ls=":", c="grey")
    ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("Sensitivity"); ax[0].set_title(f"Pneumonia, AUC {p['auc']:.3f}")
    import pandas as pd
    per = RUNS / "xray_eval" / "per_image.csv"
    if per.exists():
        df = pd.read_csv(per)
        ph = [x["rec_err"] for x in r["photos"]]
        bins = np.logspace(np.log10(min(df.rec_err.min(), min(ph))), np.log10(max(df.rec_err.max(), max(ph))), 40)
        ax[1].set_xscale("log")
        ax[1].hist(df.rec_err, bins=bins, alpha=0.7, label="chest X-rays"); ax[1].hist(ph, bins=bins, alpha=0.7, label="other photos")
        ax[1].axvline(g["threshold_p99_cxr"], c="k", ls="--", lw=0.8); ax[1].legend(frameon=False)
        ax[1].set_xlabel("Reconstruction error"); ax[1].set_title("Autoencoder error alone overlaps")
    save(fig, "xray_eval.png", "Chest X-ray: pneumonia ROC and quality gate (covid-chestxray-dataset)", figs)
    extra = []
    if per.exists():
        s_cols = [c for c in df.columns if c.startswith("s_")]
        nf = df[df.finding == "No Finding"]
        extra = [["Findings per normal film", f"{(nf[s_cols] >= 0.5).sum(axis=1).mean():.1f} at 0.50+, "
                                              f"{(nf[s_cols] >= 0.7).sum(axis=1).mean():.1f} at 0.70+ (why the app uses 0.70 for 'likely')"]]
    gate_rows = [["Photos rejected by autoencoder error alone", f"{g['photos_rejected_pct']:.0f}% (smooth photos pass)"]]
    gr = load(RUNS / "xray_gate" / "result.json")
    if gr:
        gate_rows = [["Quality gate (5-fold, grouped)", f"AUC {gr['cv_auc']:.3f}; X-rays kept {gr['cxr_kept_pct']:.1f}%, "
                                                         f"photos rejected {gr['rejected_by_kind_pct']['photo']:.0f}%, "
                                                         f"CT slices rejected {gr['rejected_by_kind_pct']['CT slice']:.0f}%"],
                     ["Autoencoder error alone", f"AUC {gr['reconstruction_error_only_auc']:.3f}"]]
    return {"title": f"Chest X-ray on an outside dataset ({g['n_cxr']} images)",
            "rows": [["Pneumonia vs no finding, AUC", f"{p['auc']:.3f} (95% CI {p['auc_95ci'][0]:.3f}-{p['auc_95ci'][1]:.3f})"],
                     ["Cases", f"{p['n_pos']} pneumonia, {p['n_neg']} no finding"],
                     ["Sensitivity / specificity at 0.70", f"{p['sens_at_0.7']:.2f} / {p['spec_at_0.7']:.2f}"],
                     ["Sensitivity / specificity at 0.50", f"{p['sens_at_0.5']:.2f} / {p['spec_at_0.5']:.2f}"],
                     *extra, *gate_rows,
                     ["Heart / both lungs outlined", f"{a['heart_found_pct']:.0f}% / {a['both_lungs_found_pct']:.0f}%"]],
            "note": "Pretrained TorchXRayVision models; this dataset was not used to train them. Only 18 films have no finding, "
                    "so the confidence interval is wide; most images are COVID-era AP films."}


def main():
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    figs = []
    ecg, deployed = ecg_section(figs)
    other = [x for x in (rhythm_section(), delineation_section(figs), xray_section(figs), ct_section(figs)) if x]
    res = {"generated": time.strftime("%Y-%m-%d %H:%M"), "ecg": ecg, "ecg_deployed": deployed,
           "ablation": ablation_section(), "other": other, "figures": figs}
    (OUT / "validation.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {OUT / 'validation.json'} with {len(figs)} figures")


if __name__ == "__main__":
    main()
