"""Train the X-ray quality gate: "is this a frontal chest X-ray?"

The autoencoder reconstruction error alone is not enough: smooth photos
(a colour wheel, a microscope image) reconstruct even better than real
X-rays. So the gate is a logistic regression on
  - the 1024 image features of the pretrained DenseNet-121 (TorchXRayVision),
  - the autoencoder reconstruction error (log),
  - how colourful the image is.
Positives: frontal chest X-rays (covid-chestxray-dataset).
Negatives: photos (scikit-image samples, crops, grey versions) and CT slices
(MSD spleen, abdominal + lung + bone windows), the most likely wrong uploads
in a hospital. Validation: 5-fold cross-validation grouped by patient / source.
    python -m ml.xray.train_gate --cxr data/cxr --ct /home/user/data/ct/Task09_Spleen
"""
import argparse
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.services.xray.analyzer import XrayAnalyzer, _center_square, gate_features, load_image  # noqa: E402
from ml.xray.evaluate import photo_bank  # noqa: E402


def png(a):
    b = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(b, "PNG")
    return b.getvalue()


def photo_negatives(rng):
    out = []
    for name, data in photo_bank():
        if name.endswith("_rot"):
            continue
        im = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        h, w = im.shape[:2]
        variants = [im, im.mean(2), np.ascontiguousarray(np.rot90(im)), 255 - im.mean(2)]
        for _ in range(4):
            s = int(min(h, w) * rng.uniform(0.4, 0.8))
            y, x = rng.integers(0, h - s + 1), rng.integers(0, w - s + 1)
            c = im[y:y + s, x:x + s]
            variants.append(c if rng.random() < 0.5 else c.mean(2))
        out += [(name, png(v)) for v in variants]
    return out


def ct_negatives(ct_dir: Path, n_cases=41):
    import nibabel as nib
    out = []
    for f in sorted(f for f in (ct_dir / "imagesTr").glob("*.nii.gz") if not f.name.startswith("."))[:n_cases]:
        v = np.asarray(nib.load(str(f)).dataobj, dtype=np.float32)
        for lo, hi in ((-160, 240), (-1000, 200), (-200, 1200)):         # abdomen, lung, bone window
            w = np.clip((v - lo) / (hi - lo), 0, 1) * 255
            ax = np.rot90(w[:, :, int(v.shape[2] * 0.5)])
            co = np.rot90(w[:, int(v.shape[1] * 0.5), :])
            out += [(f.name, png(ax)), (f.name, png(co))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cxr", type=Path, default=Path("data/cxr"))
    ap.add_argument("--ct", type=Path, default=Path("/home/user/data/ct/Task09_Spleen"))
    ap.add_argument("--out", type=Path, default=Path("weights/xray_gate"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    a = XrayAnalyzer()
    rng = np.random.default_rng(0)

    items = []                     # (label, group, kind, bytes, filename)
    meta = pd.read_csv(args.cxr / "cxr_frontal.csv")
    for _, m in meta.iterrows():
        f = args.cxr / "images" / m.filename
        if f.exists():
            items.append((1, f"p{m.patientid}", "chest X-ray", f.read_bytes(), m.filename))
    items += [(0, "photo_" + n, "photo", d, n + ".png") for n, d in photo_negatives(rng)]
    items += [(0, "ct_" + n, "CT slice", d, "ct.png") for n, d in ct_negatives(args.ct)]
    print(f"{sum(i[0] for i in items)} chest X-rays, {sum(1 - i[0] for i in items)} other images", flush=True)

    X = np.stack([gate_features(a, load_image(d, fn)) for _, _, _, d, fn in items])
    y = np.array([i[0] for i in items]); g = np.array([i[1] for i in items]); kind = np.array([i[2] for i in items])

    def model():
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))

    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    res = {"n_cxr": int(y.sum()), "n_other": int((1 - y).sum()), "cv_auc": float(roc_auc_score(y, p)),
           "cxr_kept_pct": float((p[y == 1] >= 0.5).mean() * 100),
           "other_rejected_pct": float((p[y == 0] < 0.5).mean() * 100),
           "rejected_by_kind_pct": {k: float((p[(y == 0) & (kind == k)] < 0.5).mean() * 100) for k in ("photo", "CT slice")},
           "reconstruction_error_only_auc": float(roc_auc_score(y, -X[:, -2]))}
    print(json.dumps(res, indent=1))
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model().fit(X, y), args.out / "gate.joblib")
    (args.out / "result.json").write_text(json.dumps(res, indent=1))
    run = ROOT / "ml" / "runs" / "xray_gate"; run.mkdir(parents=True, exist_ok=True)
    (run / "result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
