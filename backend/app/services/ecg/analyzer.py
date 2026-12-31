"""12-lead ECG analysis.

- reads WFDB (.hea + .dat), CSV, or JSON input
- signal quality check per lead
- beat detection and wave delineation (NeuroKit2): heart rate, PR, QRS, QT, QTc
- diagnostic classifier (our ensemble of 4 networks trained on PTB-XL, 5 superclasses)
- rhythm classifier (same architecture, 8 rhythm classes)
- explanation: which leads and which moments in time drove each finding
- cardiac timing for the 3D heart (atrial and ventricular contraction times)
"""
from __future__ import annotations

import io
import json
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, filtfilt, resample_poly

from ml.ecg.models import build_model

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SUPER_TEXT = {
    "NORM": "Normal ECG",
    "MI": "Myocardial infarction (heart attack pattern)",
    "STTC": "ST/T change (possible ischemia)",
    "CD": "Conduction disturbance (bundle branch block, AV block)",
    "HYP": "Hypertrophy (thickened heart wall)",
}
RHYTHM_TEXT = {
    "SR": "Sinus rhythm", "AFIB": "Atrial fibrillation", "STACH": "Sinus tachycardia",
    "SARRH": "Sinus arrhythmia", "SBRAD": "Sinus bradycardia", "PACE": "Paced rhythm",
    "SVARR": "Supraventricular arrhythmia", "AFLT": "Atrial flutter",
}


# ------------------------------------------------------------------ input
def read_ecg(files: dict[str, bytes]) -> tuple[np.ndarray, float, list[str]]:
    """Return (signal (T, n_leads) in mV, sampling rate, lead names)."""
    names = {k.lower(): k for k in files}
    hea = [k for k in files if k.lower().endswith(".hea")]
    if hea:
        import wfdb
        with tempfile.TemporaryDirectory() as d:
            for k, v in files.items():
                Path(d, Path(k).name).write_bytes(v)
            rec = Path(d, Path(hea[0]).name).with_suffix("")
            sig, meta = wfdb.rdsamp(str(rec))
        return np.nan_to_num(sig).astype(np.float32), float(meta["fs"]), [_norm_lead(n) for n in meta["sig_name"]]
    key = next(iter(files))
    raw = files[key]
    if key.lower().endswith(".json"):
        obj = json.loads(raw)
        leads = obj.get("leads") or LEADS
        sig = np.asarray(obj["signal"], dtype=np.float32)
        if sig.shape[0] == len(leads) and sig.shape[1] != len(leads):
            sig = sig.T
        return sig, float(obj.get("fs", 500)), [_norm_lead(n) for n in leads]
    # CSV: header row with lead names, optional "time" column, fs given by "# fs=500" or guessed
    text = raw.decode("utf-8", errors="ignore")
    fs = 500.0
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if lines[0].startswith("#"):
        for tok in lines[0][1:].split():
            if tok.startswith("fs="):
                fs = float(tok[3:])
        lines = lines[1:]
    header = [h.strip() for h in lines[0].split(",")]
    data = np.loadtxt(io.StringIO("\n".join(lines[1:])), delimiter=",", dtype=np.float32, ndmin=2)
    if header[0].lower() in ("time", "t", "seconds"):
        t = data[:, 0]
        if len(t) > 1:
            fs = float(round(1.0 / np.median(np.diff(t))))
        data, header = data[:, 1:], header[1:]
    return data, fs, [_norm_lead(h) for h in header]


def _norm_lead(n: str) -> str:
    m = {x.upper(): x for x in LEADS}
    return m.get(n.strip().upper(), n.strip())


def to_12_lead(sig: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[bool]]:
    out = np.zeros((sig.shape[0], 12), dtype=np.float32)
    present = [False] * 12
    for j, n in enumerate(names):
        if n in LEADS:
            i = LEADS.index(n)
            out[:, i], present[i] = sig[:, j], True
    # derive limb leads when only I and II were recorded (Einthoven / Goldberger)
    I, II = LEADS.index("I"), LEADS.index("II")
    if present[I] and present[II]:
        derived = {"III": out[:, II] - out[:, I], "aVR": -(out[:, I] + out[:, II]) / 2,
                   "aVL": out[:, I] - out[:, II] / 2, "aVF": out[:, II] - out[:, I] / 2}
        for n, v in derived.items():
            k = LEADS.index(n)
            if not present[k]:
                out[:, k] = v
                present[k] = True
    return out, present


def bandpass(x, fs, lo=0.5, hi=40.0):
    b, a = butter(3, [lo / (fs / 2), min(hi / (fs / 2), 0.99)], btype="band")
    return filtfilt(b, a, x, axis=0)


def lead_quality(x: np.ndarray, fs: float) -> list[dict]:
    """Flat line, clipping, high-frequency noise and baseline wander checks per lead."""
    out = []
    hi = min(40.0, fs / 2 - 1)
    b, a = butter(3, hi / (fs / 2), btype="low")
    hf = x - filtfilt(b, a, x, axis=0)                      # muscle / mains noise above 40 Hz
    bw_b, bw_a = butter(2, 0.5 / (fs / 2), btype="low")
    wander = filtfilt(bw_b, bw_a, x - x.mean(0), axis=0)   # breathing / movement drift below 0.5 Hz
    band = bandpass(x, fs, 0.5, hi)
    for i in range(x.shape[1]):
        s = band[:, i]
        amp = float(np.percentile(s, 99) - np.percentile(s, 1))
        noise = float(np.std(hf[:, i]) / (np.std(s) + 1e-6))
        drift = float(np.ptp(wander[:, i]))
        flat = amp < 0.05
        raw = x[:, i]
        clipped = amp > 0 and float(np.mean(np.abs(raw - np.median(raw)) >= np.abs(raw - np.median(raw)).max() * 0.995)) > 0.02
        status = ("flat" if flat else "noisy" if noise > 0.35 else "clipped" if clipped
                  else "baseline drift" if drift > 2.0 else "good")
        out.append({"lead": LEADS[i], "status": status, "amplitude_mv": round(amp, 2),
                    "noise_ratio": round(noise, 3), "drift_mv": round(drift, 2)})
    return out


# ------------------------------------------------------------------ models
class _MeanEnsemble(torch.nn.Module):
    """Average of member probabilities, returned as logits so callers can treat it as one model."""

    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)
        self.last_attention = None

    def forward(self, x):
        p = torch.stack([torch.sigmoid(m(x)) for m in self.members]).mean(0).clamp(1e-6, 1 - 1e-6)
        self.last_attention = next((m.last_attention for m in self.members
                                    if getattr(m, "last_attention", None) is not None), None)
        return torch.log(p / (1 - p))


def _load_member(run_dir: Path, n_classes: int):
    r = json.loads((run_dir / "result.json").read_text())
    m = build_model(r["model"], n_leads=12, n_classes=n_classes)
    m.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    return r, m.eval()


class _Net:
    """One trained network, or an ensemble (weights dir with members/ and the ensemble thresholds)."""
    NAMES = {"seresnet1d": "SE-ResNet1D", "cnn1d": "1D CNN", "resnet1d": "ResNet1D",
             "transformer": "CNN-Transformer", "bilstm": "BiLSTM"}

    def __init__(self, run_dir: Path):
        res = json.loads((run_dir / "result.json").read_text())
        self.classes = res["classes"]
        self.thresholds = np.asarray(res["thresholds"])
        self.metrics = {"test_macro_auc": res["test"]["macro_auc"], "test_macro_f1": res["test"]["macro_f1"]}
        if res.get("members"):
            loaded = [_load_member(run_dir / "members" / t, len(self.classes)) for t in res["members"]]
            first = loaded[0][0]
            self.model = _MeanEnsemble([m for _, m in loaded]).eval()
            self.name = "Ensemble of " + ", ".join(self.NAMES.get(r["model"], r["model"]) for r, _ in loaded)
        else:
            first, self.model = _load_member(run_dir, len(self.classes))
            self.name = self.NAMES.get(res["model"], res["model"])
        # all members were trained on the same folds, so they share the normalisation
        self.mean = np.asarray(first["norm_mean"], dtype=np.float32)
        self.std = np.asarray(first["norm_std"], dtype=np.float32)

    def prep(self, x100: np.ndarray) -> torch.Tensor:
        x = x100[:1000]
        if len(x) < 1000:
            x = np.pad(x, ((0, 1000 - len(x)), (0, 0)))
        return torch.from_numpy(((x - self.mean) / self.std).T.copy()[None].astype(np.float32))

    @torch.no_grad()
    def probs(self, t: torch.Tensor) -> np.ndarray:
        return torch.sigmoid(self.model(t))[0].numpy()


class ECGAnalyzer:
    _lock = threading.Lock()

    def __init__(self, weights_dir: Path):
        self.diag = _Net(weights_dir / "ecg_superclass")
        rhythm_dir = weights_dir / "ecg_rhythm"
        self.rhythm = _Net(rhythm_dir) if (rhythm_dir / "best.pt").exists() else None

    def analyze(self, files: dict[str, bytes]) -> dict:
        sig, fs, names = read_ecg(files)
        with self._lock:
            return self.analyze_array(sig, fs, names)

    def analyze_array(self, sig: np.ndarray, fs: float, names: list[str]) -> dict:
        x, present = to_12_lead(sig, names)
        if not any(present):
            raise ValueError("No standard ECG lead names found (expected I, II, III, aVR, aVL, aVF, V1-V6).")
        if len(x) < fs * 5:
            raise ValueError("ECG is shorter than 5 seconds.")
        x = x[: int(fs * 10)] if len(x) >= fs * 10 else x
        quality = lead_quality(x, fs)
        for q, p in zip(quality, present):
            if not p:
                q["status"] = "missing"

        x100 = resample_poly(x, 100, int(fs), axis=0).astype(np.float32) if int(fs) != 100 else x
        t = self.diag.prep(x100)
        for i, p in enumerate(present):
            if not p:
                t[0, i] = 0.0
        p_diag = self.diag.probs(t)
        diag = self._findings(self.diag, p_diag, SUPER_TEXT)
        lead_importance = self._lead_occlusion(self.diag, t, p_diag)
        attention = self._time_attention(self.diag, t, len(x), fs)
        rhythm = []
        if self.rhythm is not None:
            rhythm = self._findings(self.rhythm, self.rhythm.probs(t), RHYTHM_TEXT)

        filt = bandpass(x, fs)
        from .delineation import measure
        try:
            intervals, timing = measure(filt[:, [i for i, p in enumerate(present) if p]], fs)
        except ValueError as e:
            intervals, timing = {"n_beats": 0, "flags": [str(e)]}, {"r_peaks_s": []}
        # In atrial fibrillation / flutter there is no organised P wave, so a "P" found on the
        # median beat is noise. The rhythm network (AFIB AUC 0.99 on the test fold) decides this.
        af = [d for d in rhythm if d["code"] in ("AFIB", "AFLT") and d["positive"]]
        if af and "pr_ms" in intervals:
            intervals.pop("pr_ms")
            intervals["p_wave_found"] = False
            intervals.setdefault("flags", []).append(f"PR not measured: {af[0]['label'].lower()} suspected by the rhythm model")
            for k in ("p_onsets_s", "p_peaks_s"):
                if k in timing:
                    timing[k] = [None] * len(timing[k])
            if "median_beat" in timing:
                for k in ("p_on", "p_peak"):
                    timing["median_beat"]["waves_s"].pop(k, None)
        step = max(1, int(round(fs / 250)))           # send ~250 Hz to the browser
        return {
            "fs": fs / step, "duration_s": round(len(x) / fs, 2), "leads": LEADS,
            "lead_present": present, "signal_mv": np.round(filt[::step].T, 4).tolist(),
            "quality": quality, "diagnosis": diag, "rhythm": rhythm,
            "intervals": intervals, "cardiac_timing": timing,
            "lead_importance": lead_importance, "attention": attention,
            "model": {"name": f"{self.diag.name} (trained by us on PTB-XL)", **self.diag.metrics},
        }

    @staticmethod
    def _findings(net: _Net, p: np.ndarray, text: dict) -> list[dict]:
        out = []
        for c, prob, thr in zip(net.classes, p, net.thresholds):
            # a score on a 0-1 scale where 0.5 sits on the tuned threshold (easier to read)
            calibrated = float(0.5 * prob / thr) if prob < thr else float(0.5 + 0.5 * (prob - thr) / max(1 - thr, 1e-6))
            out.append({"code": c, "label": text.get(c, c), "probability": float(prob), "threshold": float(thr),
                        "score": round(calibrated, 4), "positive": bool(prob >= thr)})
        return sorted(out, key=lambda d: -d["score"])

    @torch.no_grad()
    def _lead_occlusion(self, net: _Net, t: torch.Tensor, base: np.ndarray) -> dict:
        """Remove one lead at a time (all 12 in one batch) and see how much each finding drops."""
        batch = t.repeat(12, 1, 1)
        for i in range(12):
            batch[i, i] = 0.0
        drops = base[None] - torch.sigmoid(net.model(batch)).numpy()
        out = {}
        for c, name in enumerate(net.classes):
            d = np.clip(drops[:, c], 0, None)
            out[name] = (d / (d.max() + 1e-8)).round(3).tolist()
        return out

    @torch.no_grad()
    def _time_attention(self, net: _Net, t: torch.Tensor, n: int, fs: float) -> list[float]:
        net.model(t)
        w = getattr(net.model, "last_attention", None)
        if w is None:
            return []
        w = w[0].numpy()
        w = (w - w.min()) / (w.max() - w.min() + 1e-8)
        return np.round(np.interp(np.linspace(0, len(w) - 1, 200), np.arange(len(w)), w), 3).tolist()


# ------------------------------------------------------------------ baseline delineation
# NeuroKit2 wavelet method on one lead. Kept as the comparison baseline in
# ml/ecg/validate_delineation.py; the app uses delineation.measure (12-lead median beat).
def delineate(lead: np.ndarray, fs: float) -> tuple[dict, dict]:
    """Heart rate and clinical intervals from one lead, plus beat timing for the 3D heart."""
    import neurokit2 as nk
    clean = nk.ecg_clean(lead, sampling_rate=int(fs))
    _, info = nk.ecg_peaks(clean, sampling_rate=int(fs))
    r = np.asarray(info["ECG_R_Peaks"], dtype=int)
    intervals: dict = {"n_beats": int(len(r))}
    timing: dict = {"r_peaks_s": (r / fs).round(3).tolist()}
    if len(r) < 3:
        return intervals, timing
    rr = np.diff(r) / fs
    hr = 60 / rr
    intervals.update({"heart_rate_bpm": round(float(np.median(hr)), 1), "rr_ms": round(float(np.median(rr) * 1000)),
                      "rr_sd_ms": round(float(np.std(rr) * 1000), 1),
                      "rmssd_ms": round(float(np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000), 1)})
    try:
        _, waves = nk.ecg_delineate(clean, r, sampling_rate=int(fs), method="dwt")
    except Exception:
        return intervals, timing

    def arr(k):
        return np.asarray(waves.get(k, [np.nan] * len(r)), dtype=float)

    p_on, p_peak, qrs_on, qrs_off = arr("ECG_P_Onsets"), arr("ECG_P_Peaks"), arr("ECG_R_Onsets"), arr("ECG_R_Offsets")
    t_off, t_peak = arr("ECG_T_Offsets"), arr("ECG_T_Peaks")
    med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else None
    pr = med((qrs_on - p_on) / fs * 1000)
    qrs = med((qrs_off - qrs_on) / fs * 1000)
    qt = med((t_off - qrs_on) / fs * 1000)
    if qt:
        qtc = qt / np.sqrt(np.median(rr))                     # Bazett
        intervals["qtc_ms"] = round(float(qtc))
    for k, v in (("pr_ms", pr), ("qrs_ms", qrs), ("qt_ms", qt)):
        if v is not None and np.isfinite(v):
            intervals[k] = round(v)
    flags = []
    if intervals.get("pr_ms") and intervals["pr_ms"] > 200:
        flags.append("PR > 200 ms (first-degree AV block range)")
    if intervals.get("qrs_ms") and intervals["qrs_ms"] >= 120:
        flags.append("QRS >= 120 ms (wide QRS)")
    if intervals.get("qtc_ms") and intervals["qtc_ms"] > 470:
        flags.append("QTc > 470 ms (long QT range)")
    hrm = intervals["heart_rate_bpm"]
    if hrm > 100:
        flags.append("Heart rate above 100 bpm")
    elif hrm < 50:
        flags.append("Heart rate below 50 bpm")
    intervals["flags"] = flags
    s = lambda v: [None if not np.isfinite(a) else round(a / fs, 3) for a in v]
    timing.update({"p_onsets_s": s(p_on), "p_peaks_s": s(p_peak), "qrs_onsets_s": s(qrs_on),
                   "qrs_offsets_s": s(qrs_off), "t_peaks_s": s(t_peak), "t_offsets_s": s(t_off)})
    return intervals, timing
