"""Build the PTB-XL training arrays.

Reads the raw PTB-XL files (100 Hz version), turns the SCP codes into the
5 diagnostic superclasses and the rhythm classes, and saves everything as
compressed numpy files so training does not have to parse 21,799 WFDB files
every time.

    python -m ml.ecg.prepare_data --ptbxl data/ptbxl --out data/ecg_cache
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
# Rhythm statements with enough examples in PTB-XL to learn and test fairly.
RHYTHMS = ["SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE", "SVARR", "AFLT"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def load_labels(ptbxl: Path) -> pd.DataFrame:
    db = pd.read_csv(ptbxl / "ptbxl_database.csv", index_col="ecg_id")
    db.scp_codes = db.scp_codes.apply(ast.literal_eval)
    scp = pd.read_csv(ptbxl / "scp_statements.csv", index_col=0)
    diag = scp[scp.diagnostic == 1]

    def superclass(codes: dict) -> list[str]:
        out = set()
        for code, likelihood in codes.items():
            # PTB-XL convention: diagnostic statements count when listed
            # (likelihood 0 means "unknown likelihood", which is still a label).
            if code in diag.index:
                out.add(diag.loc[code].diagnostic_class)
        return sorted(out)

    def rhythm(codes: dict) -> list[str]:
        return sorted(c for c in codes if c in RHYTHMS)

    db["superclass"] = db.scp_codes.apply(superclass)
    db["rhythm"] = db.scp_codes.apply(rhythm)
    return db


def multi_hot(lists, classes) -> np.ndarray:
    y = np.zeros((len(lists), len(classes)), dtype=np.float32)
    idx = {c: i for i, c in enumerate(classes)}
    for r, labels in enumerate(lists):
        for lab in labels:
            if lab in idx:
                y[r, idx[lab]] = 1.0
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", type=Path, default=Path("data/ptbxl"))
    ap.add_argument("--out", type=Path, default=Path("data/ecg_cache"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    db = load_labels(args.ptbxl)
    signals = np.zeros((len(db), 1000, 12), dtype=np.float32)
    for i, fn in enumerate(db.filename_lr):
        sig, meta = wfdb.rdsamp(str(args.ptbxl / fn))
        assert [s.upper() for s in meta["sig_name"]] == [s.upper() for s in LEADS], meta["sig_name"]
        signals[i] = np.nan_to_num(sig[:1000]).astype(np.float32)
        if i % 2000 == 0:
            print(f"read {i}/{len(db)}")

    y_super = multi_hot(db.superclass, SUPERCLASSES)
    y_rhythm = multi_hot(db.rhythm, RHYTHMS)
    meta = db[["patient_id", "age", "sex", "strat_fold", "baseline_drift", "static_noise",
               "burst_noise", "electrodes_problems", "pacemaker", "report"]].copy()
    meta["ecg_id"] = db.index
    meta["n_super"] = y_super.sum(1)
    meta.reset_index(drop=True).to_csv(args.out / "meta.csv", index=False)
    np.savez_compressed(args.out / "ptbxl_100hz.npz", X=signals, y_super=y_super,
                        y_rhythm=y_rhythm, fold=db.strat_fold.values, ecg_id=db.index.values)
    (args.out / "classes.json").write_text(json.dumps(
        {"superclass": SUPERCLASSES, "rhythm": RHYTHMS, "leads": LEADS, "fs": 100}, indent=2))
    print("saved", signals.shape, "superclass counts", y_super.sum(0), "rhythm counts", y_rhythm.sum(0))


if __name__ == "__main__":
    main()
