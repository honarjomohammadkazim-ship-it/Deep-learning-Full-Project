"""Evaluate the chest X-ray part on public data the models were not trained on.

1. Quality gate: reconstruction error of real chest X-rays vs. ordinary photos
   (scikit-image sample photos + the CIFAR-style test images bundled with it)
   -> picks the rejection threshold.
2. Pneumonia screening: covid-chestxray-dataset (Cohen et al. 2020) frontal
   images. Positive = any pneumonia finding, negative = "No Finding".
   Score = max(Pneumonia, Lung Opacity, Consolidation, Infiltration).
3. Anatomy: fraction of images where heart and both lungs were found, and the
   distribution of the cardiothoracic ratio.
    python -m ml.xray.evaluate --cxr data/cxr --out ml/runs/xray_eval
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
from app.services.xray.analyzer import XrayAnalyzer, _center_square, load_image  # noqa: E402


def photo_bank():
    import skimage.data as sd
    names = ["astronaut", "coffee", "chelsea", "camera", "rocket", "coins", "horse", "hubble_deep_field",
             "immunohistochemistry", "moon", "page", "text", "grass", "gravel", "brick", "clock", "cell", "retina",
             "skin", "colorwheel", "cat", "logo", "microaneurysms", "eagle", "binary_blobs", "checkerboard"]
    out = []
    for n in names:
        try:
            im = np.asarray(getattr(sd, n)())
        except Exception:
            continue
        if im.dtype == bool:
            im = im.astype(np.uint8) * 255
        if im.ndim == 3 and im.shape[2] == 4:
            im = im[..., :3]
        b = io.BytesIO()
        Image.fromarray(im.astype(np.uint8)).save(b, "PNG")
        out.append((n, b.getvalue()))
        # also a flipped/rotated copy to double the set
        b2 = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(np.rot90(im)).astype(np.uint8)).save(b2, "PNG")
        out.append((n + "_rot", b2.getvalue()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cxr", type=Path, default=Path("data/cxr"))
    ap.add_argument("--out", type=Path, default=Path("ml/runs/xray_eval"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    a = XrayAnalyzer()
    meta = pd.read_csv(args.cxr / "cxr_frontal.csv")
    meta = meta[meta.finding != "todo"]
    if args.limit:
        meta = meta.sample(args.limit, random_state=0)

    rows = []
    for _, m in meta.iterrows():
        f = args.cxr / "images" / m.filename
        if not f.exists():
            continue
        img = load_image(f.read_bytes(), m.filename)
        sq, _ = _center_square(img.array)
        err = a.reconstruction_error(sq)
        res = a.analyze(img, heatmaps_for=0)
        sc = {x["name"]: x["score"] for x in res["findings"]}
        rows.append({"file": m.filename, "finding": m.finding, "view": m.view, "rec_err": err,
                     "pneumonia_like": max(sc.get(k, 0) for k in ("Pneumonia", "Lung Opacity", "Consolidation", "Infiltration")),
                     "pneumonia": sc.get("Pneumonia"), "ctr": res["measurements"].get("ctr"),
                     "has_heart": res["anatomy"]["areas_px"].get("Heart", 0) > 500,
                     "has_lungs": min(res["anatomy"]["areas_px"].get("Left Lung", 0), res["anatomy"]["areas_px"].get("Right Lung", 0)) > 2000,
                     **{f"s_{k}": v for k, v in sc.items()}})
        if len(rows) % 50 == 0:
            print(len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "per_image.csv", index=False)

    photos = []
    for n, data in photo_bank():
        img = load_image(data, n + ".png")
        sq, _ = _center_square(img.array)
        photos.append({"name": n, "rec_err": a.reconstruction_error(sq)})
    ph = pd.DataFrame(photos)

    y = np.r_[np.zeros(len(df)), np.ones(len(ph))]
    s = np.r_[df.rec_err.values, ph.rec_err.values]
    gate_auc = float(roc_auc_score(y, s))
    # threshold: keep 99% of real chest X-rays
    thr = float(np.percentile(df.rec_err, 99))
    gate = {"auc": gate_auc, "threshold_p99_cxr": thr, "cxr_kept_pct": float((df.rec_err < thr).mean() * 100),
            "photos_rejected_pct": float((ph.rec_err >= thr).mean() * 100), "n_cxr": len(df), "n_photos": len(ph),
            "cxr_err_median": float(df.rec_err.median()), "photo_err_median": float(ph.rec_err.median())}

    df["positive"] = df.finding.str.startswith("Pneumonia")
    sub = df[df.positive | (df.finding == "No Finding")]
    yp, sp = sub.positive.astype(int).values, sub.pneumonia_like.values
    fpr, tpr, th = roc_curve(yp, sp)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(1000):
        i = rng.integers(0, len(yp), len(yp))
        if 0 < yp[i].sum() < len(i):
            boots.append(roc_auc_score(yp[i], sp[i]))
    pneu = {"n_pos": int(yp.sum()), "n_neg": int((1 - yp).sum()), "auc": float(roc_auc_score(yp, sp)),
            "auc_95ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "sens_at_0.5": float((sp[yp == 1] >= 0.5).mean()), "spec_at_0.5": float((sp[yp == 0] < 0.5).mean()),
            "sens_at_0.6": float((sp[yp == 1] >= 0.6).mean()), "spec_at_0.6": float((sp[yp == 0] < 0.6).mean()),
            "sens_at_0.7": float((sp[yp == 1] >= 0.7).mean()), "spec_at_0.7": float((sp[yp == 0] < 0.7).mean()),
            "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()}}
    anat = {"heart_found_pct": float(df.has_heart.mean() * 100), "both_lungs_found_pct": float(df.has_lungs.mean() * 100),
            "ctr_median_no_finding": float(df[df.finding == "No Finding"].ctr.median()),
            "ctr_median_pneumonia": float(df[df.positive].ctr.median())}
    res = {"quality_gate": gate, "pneumonia": pneu, "anatomy": anat, "photos": photos}
    (args.out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "photos"}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
