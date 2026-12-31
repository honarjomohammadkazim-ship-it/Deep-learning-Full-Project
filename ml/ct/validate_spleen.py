"""Check TotalSegmentator against expert spleen outlines (Medical Segmentation Decathlon, Task09).

For every labelled CT: run the same segmentation the app uses (fast mode),
compare the predicted spleen with the expert mask (Dice score) and compare
spleen volumes.
    python -m ml.ct.validate_spleen --msd data/Task09_Spleen --out ml/runs/ct_spleen
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--msd", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("ml/runs/ct_spleen"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from totalsegmentator.python_api import totalsegmentator
    from totalsegmentator.map_to_binary import class_map
    spleen_id = {v: k for k, v in class_map["total"].items()}["spleen"]

    cases = sorted(p for p in (args.msd / "imagesTr").glob("spleen_*.nii.gz") if not p.name.startswith("._"))
    if args.limit:
        cases = cases[: args.limit]
    rows = []
    res_file = args.out / "result.json"
    if res_file.exists():
        rows = json.loads(res_file.read_text())["cases"]
    done = {r["case"] for r in rows}
    for img_path in cases:
        if img_path.name in done:
            continue
        lab_img = nib.load(str(args.msd / "labelsTr" / img_path.name))
        t0 = time.time()
        with tempfile.TemporaryDirectory() as d:
            seg_path = Path(d) / "seg.nii.gz"
            totalsegmentator(str(img_path), str(seg_path), ml=True, fast=True, device="cpu", quiet=True)
            seg_img = nib.load(str(seg_path))
            seg_on_label = resample_from_to(seg_img, lab_img, order=0)
        pred = np.asarray(seg_on_label.dataobj) == spleen_id
        gt = np.asarray(lab_img.dataobj) > 0
        vox_ml = float(np.prod(lab_img.header.get_zooms()[:3])) / 1000
        rows.append({"case": img_path.name, "dice": round(float(dice(pred, gt)), 4),
                     "vol_expert_ml": round(float(gt.sum() * vox_ml), 1), "vol_ai_ml": round(float(pred.sum() * vox_ml), 1),
                     "seconds": round(time.time() - t0, 1), "slices": int(gt.shape[2])})
        print(rows[-1], flush=True)
        d = np.array([r["dice"] for r in rows])
        ve, va = np.array([r["vol_expert_ml"] for r in rows]), np.array([r["vol_ai_ml"] for r in rows])
        summary = {"n": len(rows), "dice_mean": float(d.mean()), "dice_median": float(np.median(d)),
                   "dice_min": float(d.min()), "volume_mae_ml": float(np.abs(ve - va).mean()),
                   "volume_corr": float(np.corrcoef(ve, va)[0, 1]) if len(rows) > 2 else None,
                   "mean_seconds": float(np.mean([r["seconds"] for r in rows]))}
        res_file.write_text(json.dumps({"summary": summary, "cases": rows}, indent=2))
    print(json.loads(res_file.read_text())["summary"])


if __name__ == "__main__":
    main()
