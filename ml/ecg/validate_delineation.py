"""Compare automatic PR / QRS / QT with cardiologist annotations (LUDB, 200 ECGs).

LUDB marks the start, peak and end of every P, QRS and T wave in every lead.
For each record we take the expert's global boundaries (earliest onset and latest
offset over the 12 leads, median over beats) and compare them with:
  - our median-beat 12-lead method (app/services/ecg/delineation.py)
  - NeuroKit2 wavelet delineation on lead II (a common open-source baseline)

Records 1-100 were used to choose the thresholds, records 101-200 are reported
as the held-out result.
    python -m ml.ecg.validate_delineation --ludb data/ludb
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import wfdb

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
from app.services.ecg.analyzer import bandpass, delineate as nk_delineate  # noqa: E402
from app.services.ecg.delineation import measure  # noqa: E402

LEADS = ["i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6"]


def expert_intervals(rec: Path, fs: float) -> dict:
    """Median over beats of global expert intervals (ms)."""
    per_lead = []
    for ld in LEADS:
        ann = wfdb.rdann(str(rec), ld)
        sym, smp = ann.symbol, ann.sample
        waves = []
        i = 0
        while i < len(sym):
            if sym[i] in ("p", "N", "t") and i > 0 and i + 1 < len(sym) and sym[i - 1] == "(" and sym[i + 1] == ")":
                waves.append((sym[i], smp[i - 1], smp[i], smp[i + 1]))
            i += 1
        per_lead.append(waves)
    # anchor beats on lead II QRS peaks
    anchors = [w[2] for w in per_lead[1] if w[0] == "N"]
    pr, qrs, qt = [], [], []
    for a in anchors:
        q_on, q_off, p_on, t_off = [], [], [], []
        for waves in per_lead:
            for kind, on, pk, off in waves:
                if kind == "N" and abs(pk - a) < 0.1 * fs:
                    q_on.append(on); q_off.append(off)
                elif kind == "p" and 0.04 * fs < a - pk < 0.4 * fs:
                    p_on.append(on)
                elif kind == "t" and 0.1 * fs < pk - a < 0.6 * fs:
                    t_off.append(off)
        if q_on:
            qrs.append((max(q_off) - min(q_on)) / fs * 1000)
            if p_on:
                pr.append((min(q_on) - min(p_on)) / fs * 1000)
            if t_off:
                qt.append((max(t_off) - min(q_on)) / fs * 1000)
    med = lambda v: float(np.median(v)) if len(v) else None
    return {"pr_ms": med(pr), "qrs_ms": med(qrs), "qt_ms": med(qt)}


def stats(err):
    e = np.array([v for v in err if v is not None])
    if not len(e):
        return None
    return {"n": int(len(e)), "mean_error_ms": round(float(e.mean()), 1), "sd_ms": round(float(e.std()), 1),
            "mae_ms": round(float(np.abs(e).mean()), 1), "within_10ms_pct": round(float((np.abs(e) <= 10).mean() * 100), 1),
            "within_20ms_pct": round(float((np.abs(e) <= 20).mean() * 100), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ludb", type=Path, default=Path("data/ludb"))
    ap.add_argument("--out", type=Path, default=Path("ml/runs/ecg_delineation"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rid in range(1, 201):
        rec = args.ludb / "data" / str(rid)
        sig, meta = wfdb.rdsamp(str(rec))
        fs = float(meta["fs"])
        x = bandpass(np.nan_to_num(sig), fs)
        exp = expert_intervals(rec, fs)
        try:
            ours, _ = measure(x, fs)
        except Exception as e:  # report, do not hide
            ours = {"error": str(e)}
        try:
            nk, _ = nk_delineate(x[:, 1], fs)
        except Exception as e:
            nk = {"error": str(e)}
        rows.append({"record": rid, "expert": exp, "ours": ours, "neurokit": nk})
    res = {}
    for split, ids in (("tuning_1_100", range(1, 101)), ("heldout_101_200", range(101, 201))):
        sel = [r for r in rows if r["record"] in ids]
        res[split] = {}
        for method in ("ours", "neurokit"):
            res[split][method] = {}
            for k in ("pr_ms", "qrs_ms", "qt_ms"):
                err = [(r[method].get(k) - r["expert"][k]) if (r[method].get(k) is not None and r["expert"][k] is not None) else None
                       for r in sel]
                missing = sum(1 for r in sel if r["expert"][k] is not None and r[method].get(k) is None)
                s = stats(err)
                if s:
                    s["missed"] = missing
                res[split][method][k] = s
    (args.out / "result.json").write_text(json.dumps({"summary": res, "records": rows}, indent=1, default=str))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
