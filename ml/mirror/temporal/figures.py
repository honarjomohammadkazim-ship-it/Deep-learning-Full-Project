"""Figures for the temporal-model study (reads reports/mirror/temporal/temporal_metrics.json)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parents[3] / "reports" / "mirror" / "temporal"
PH = ["standing", "descending", "bottom", "ascending"]
NAMES = {"mlp": "MLP", "cnn": "1D-CNN", "gru": "GRU", "tcn": "TCN", "transformer": "Transformer",
         "random_forest": "Random forest", "grad_boost": "Gradient boosting", "rule": "Knee-angle rule"}
DEEP_C, BASE_C, RULE_C = "#1f6f8f", "#8aa4b8", "#c0392b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def main():
    m = json.loads((OUT / "temporal_metrics.json").read_text(encoding="utf-8"))
    models = m["models"]
    order = sorted(models, key=lambda k: models[k]["f1"]["mean"])

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key, title in [(axs[0], "f1", "Phase macro F1 (higher is better)"),
                           (axs[1], "rep_mae", "Repetition count error per video (lower is better)")]:
        vals = [models[k][key]["mean"] for k in order]
        sds = [models[k][key]["sd"] for k in order]
        col = [DEEP_C if k in ("mlp", "cnn", "gru", "tcn", "transformer") else RULE_C if k == "rule" else BASE_C for k in order]
        ax.barh([NAMES[k] for k in order], vals, xerr=sds, color=col, capsize=2)
        for i, (v, sd) in enumerate(zip(vals, sds)):
            ax.text(v + sd, i, f"  {v:.2f}", va="center", fontsize=8)
        ax.set_title(title, fontsize=9)
    save(fig, "model_comparison.png")

    best = max((k for k in models if k in ("mlp", "cnn", "gru", "tcn", "transformer")), key=lambda k: models[k]["f1"]["mean"])
    for k in sorted({best, "tcn"}):
        cm = np.asarray(models[k]["confusion"], float)
        cmn = cm / cm.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(4, 3.4))
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
        ax.set_xticks(range(4), PH, rotation=30)
        ax.set_yticks(range(4), PH)
        ax.set_xlabel("predicted")
        ax.set_ylabel("reference")
        ax.set_title(f"{NAMES[k]}, all 5 test folds", fontsize=9)
        save(fig, f"confusion_{k}.png")

    ex = m.get("example")
    if ex:
        t = np.arange(len(ex["knee"])) / 30
        fig, axs = plt.subplots(2, 1, figsize=(9, 3.6), sharex=True, gridspec_kw={"height_ratios": [2, 1.2]})
        axs[0].plot(t, ex["knee"], color="k", lw=1)
        axs[0].set_ylabel("hip height\n(1 = standing)")
        axs[0].set_title(f"Person {ex['person']}, {ex['view']} camera (test fold)", fontsize=9)
        cols = ["#cfd8dc", "#e67e22", "#1f6f8f", "#27ae60"]
        for row, key in enumerate(["ref", "tcn", "rule"]):
            lab = np.asarray(ex[key])
            for c in range(4):
                idx = np.where(lab == c)[0]
                axs[1].scatter(t[idx], np.full(len(idx), 2 - row), color=cols[c], s=4, marker="s")
        axs[1].set_yticks([2, 1, 0], ["reference", "TCN (live)", "rule (live)"])
        axs[1].set_xlabel("seconds")
        for c in range(4):
            axs[1].scatter([], [], color=cols[c], label=PH[c], marker="s")
        axs[1].legend(ncol=4, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.45))
        save(fig, "phase_timeline.png")

    ab = m["ablations"]
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    names = list(ab)
    ax.barh(names[::-1], [ab[n]["f1_mean"] for n in names][::-1], xerr=[ab[n]["f1_sd"] for n in names][::-1],
            color=DEEP_C, capsize=2)
    for i, n in enumerate(names[::-1]):
        ax.text(ab[n]["f1_mean"] + ab[n]["f1_sd"], i, f" {ab[n]['f1_mean']:.3f}", va="center", fontsize=8)
    ax.set_xlabel("phase macro F1 (TCN, 5 folds)")
    ax.set_xlim(0, 1)
    save(fig, "ablations.png")

    ae = m["autoencoder"]
    fig, ax = plt.subplots(figsize=(5.5, 2.4))
    ks = list(ae)
    ax.bar([k.replace("_", " ") for k in ks], [ae[k]["auc_mean"] for k in ks], yerr=[ae[k]["auc_sd"] for k in ks],
           color=DEEP_C, capsize=2)
    ax.axhline(0.5, color="#888", lw=0.8, ls="--")
    ax.set_ylim(0, 1)
    ax.set_ylabel("ROC AUC")
    ax.set_title("Autoencoder: real squats vs the same squats with a synthetic fault", fontsize=9)
    save(fig, "autoencoder_auc.png")
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
