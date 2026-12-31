"""Global 12-lead wave delineation on the median beat.

Hospital ECG machines measure PR, QRS and QT on a representative (median)
beat using all leads together, because a wave can start earlier in one lead
than in another. This module does the same:

1. R peaks in the best lead (NeuroKit2), then a median beat for every lead
2. QRS onset/offset from the spatial velocity (how fast the 12-lead vector moves)
3. P and T waves from the spatial magnitude of the baseline-corrected beat;
   P onset and T end by the tangent method
4. intervals are reported with the beat-to-beat RR statistics

Validated against cardiologist annotations in ml/ecg/validate_delineation.py (LUDB).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

PRE, POST = 0.40, 0.70           # seconds before / after R in the median beat


def _lowpass(x, fs, hz):
    b, a = butter(3, hz / (fs / 2), btype="low")
    return filtfilt(b, a, x, axis=0)


def _smooth(x, n):
    n = max(1, int(n))
    return np.convolve(x, np.ones(n) / n, mode="same")


def r_peaks(x: np.ndarray, fs: float) -> np.ndarray:
    import neurokit2 as nk
    # pick the lead with the clearest QRS (largest kurtosis of the cleaned signal)
    best, best_score = 1 if x.shape[1] > 1 else 0, -1.0
    for i in range(x.shape[1]):
        s = x[:, i]
        if np.std(s) < 1e-3:
            continue
        z = (s - s.mean()) / s.std()
        k = float(np.mean(z ** 4))
        if k > best_score:
            best, best_score = i, k
    clean = nk.ecg_clean(x[:, best], sampling_rate=int(fs))
    _, info = nk.ecg_peaks(clean, sampling_rate=int(fs), method="neurokit")
    return np.asarray(info["ECG_R_Peaks"], dtype=int)


def median_beat(x: np.ndarray, r: np.ndarray, fs: float) -> tuple[np.ndarray, int]:
    pre, post = int(PRE * fs), int(POST * fs)
    beats = [x[p - pre:p + post] for p in r if p - pre >= 0 and p + post <= len(x)]
    if len(beats) < 2:
        raise ValueError("Too few complete beats to measure intervals.")
    return np.median(np.stack(beats), axis=0), pre


# thresholds and bias corrections chosen on LUDB records 1-100 only (ml/ecg/validate_delineation.py)
PARAMS = {"qrs_thr": 0.10, "t_mode": "tangent", "t_frac": 0.15, "t_shift_ms": 38.0, "t_pct": 75, "qrs_bias_ms": 34.0, "p_shift_ms": -15.0}


def delineate_median(beat: np.ndarray, fs: float, rr_s: float, zero: int, params: dict | None = None) -> dict:
    """Return wave boundaries (seconds relative to R) on a median beat (T, leads)."""
    P = {**PARAMS, **(params or {})}
    ms = fs / 1000.0
    vel = np.sqrt((np.diff(beat, axis=0, prepend=beat[:1]) ** 2).sum(1))
    vel = _smooth(vel, 8 * ms)
    win = slice(int(zero - 60 * ms), int(zero + 60 * ms))
    vmax = vel[win].max()
    thr = P["qrs_thr"] * vmax

    def walk(start, step, limit, need):
        i, run = start, 0
        while 0 < i < len(vel) - 1 and abs(i - zero) < limit:
            run = run + 1 if vel[i] < thr else 0
            if run >= need:
                return i - step * (need - 1)
            i += step
        return i

    qrs_on = walk(int(zero - 10 * ms), -1, 160 * ms, int(8 * ms))
    qrs_off = walk(int(zero + 10 * ms), +1, 220 * ms, int(12 * ms))

    lp = _lowpass(beat, fs, 12.0)
    iso = lp[max(qrs_on - int(30 * ms), 0):max(qrs_on - int(10 * ms), 1)].mean(0)    # PR segment level
    mag = np.sqrt(((lp - iso) ** 2).sum(1))

    # T wave
    t_lo = qrs_off + int(60 * ms)
    t_hi = min(len(mag) - 1, int(zero + min(0.60, 0.72 * rr_s) * fs))
    half = P["qrs_bias_ms"] / 2 * ms                 # calibration learned on LUDB records 1-100
    out = {"qrs_on": (qrs_on - half - zero) / fs, "qrs_off": (qrs_off + half - zero) / fs}
    if t_hi - t_lo > 20 * ms:
        tp = t_lo + int(np.argmax(mag[t_lo:t_hi]))
        seg_end = min(len(mag) - 1, tp + int(250 * ms))
        slope = np.diff(mag[tp:seg_end])
        if len(slope):
            k = int(np.argmin(slope))
            if P["t_mode"] == "leads":
                ends = []
                for li in range(lp.shape[1]):
                    sgl = lp[:, li] - iso[li]
                    seg_l = sgl[t_lo:t_hi]
                    j = int(np.argmax(np.abs(seg_l)))
                    amp = seg_l[j]
                    if abs(amp) < 0.08:
                        continue
                    tpl = t_lo + j
                    a = np.sign(amp) * sgl[tpl:min(len(sgl), tpl + int(250 * ms))]
                    d = np.diff(a)
                    if len(d) < 3:
                        continue
                    kk = int(np.argmin(d))
                    if d[kk] >= 0:
                        continue
                    ends.append(tpl + kk + a[kk] / -d[kk])
                t_end = float(np.percentile(ends, P["t_pct"])) if ends else tp + k
            elif P["t_mode"] == "tangent":
                base = mag[tp:min(len(mag), tp + int(400 * ms))].min()
                t_end = tp + k + (mag[tp + k] - base) / max(-slope[k], 1e-9)
            else:                                   # first drop below a fraction of the T peak height
                below = np.where(mag[tp:seg_end + int(150 * ms)] < P["t_frac"] * mag[tp])[0]
                t_end = tp + (below[0] if len(below) else seg_end - tp)
            t_end += P["t_shift_ms"] * ms
            out["t_peak"] = (tp - zero) / fs
            out["t_end"] = (min(t_end, seg_end + 50 * ms) - zero) / fs

    # P wave (absent in atrial fibrillation)
    p_lo, p_hi = max(int(qrs_on - 300 * ms), 0), int(qrs_on - 30 * ms)
    if p_hi - p_lo > 30 * ms:
        seg = mag[p_lo:p_hi]
        pp = p_lo + int(np.argmax(seg))
        noise = np.std(np.diff(_lowpass(beat, fs, 40.0), axis=0)) * 2
        if mag[pp] > max(0.04, 2.5 * noise):
            rise = np.diff(mag[p_lo:pp + 1])
            if len(rise) > 3:
                k = int(np.argmax(rise))
                base = mag[max(p_lo - int(60 * ms), 0):pp].min()
                p_on = p_lo + k - (mag[p_lo + k] - base) / max(rise[k], 1e-9)
                out["p_peak"] = (pp - zero) / fs
                out["p_on"] = (max(p_on, p_lo - 40 * ms) + P["p_shift_ms"] * ms - zero) / fs
    return out


def measure(x: np.ndarray, fs: float, r: np.ndarray | None = None, params: dict | None = None) -> tuple[dict, dict]:
    """Intervals (ms) and per-beat timing (s) for the 3D heart."""
    if r is None:
        r = r_peaks(x, fs)
    intervals: dict = {"n_beats": int(len(r))}
    timing: dict = {"r_peaks_s": (r / fs).round(3).tolist()}
    if len(r) < 3:
        return intervals, timing
    rr = np.diff(r) / fs
    intervals.update({"heart_rate_bpm": round(float(60 / np.median(rr)), 1), "rr_ms": round(float(np.median(rr) * 1000)),
                      "rr_sd_ms": round(float(np.std(rr) * 1000), 1),
                      "rmssd_ms": round(float(np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000), 1)})
    beat, zero = median_beat(x, r, fs)
    w = delineate_median(beat, fs, float(np.median(rr)), zero, params)
    qrs = (w["qrs_off"] - w["qrs_on"]) * 1000
    intervals["qrs_ms"] = round(qrs)
    if "p_on" in w:
        intervals["pr_ms"] = round((w["qrs_on"] - w["p_on"]) * 1000)
    if "t_end" in w:
        qt = (w["t_end"] - w["qrs_on"]) * 1000
        intervals["qt_ms"] = round(qt)
        intervals["qtc_ms"] = round(qt / np.sqrt(np.median(rr)))
    intervals["p_wave_found"] = "p_on" in w
    flags = []
    if intervals.get("pr_ms") and intervals["pr_ms"] > 200:
        flags.append("PR > 200 ms (first-degree AV block range)")
    if qrs >= 120:
        flags.append("QRS >= 120 ms (wide QRS)")
    if intervals.get("qtc_ms") and intervals["qtc_ms"] > 470:
        flags.append("QTc > 470 ms (long QT range)")
    if not intervals["p_wave_found"] and intervals["rr_sd_ms"] > 80:
        flags.append("No clear P wave and irregular RR (check for atrial fibrillation)")
    if intervals["heart_rate_bpm"] > 100:
        flags.append("Heart rate above 100 bpm")
    elif intervals["heart_rate_bpm"] < 50:
        flags.append("Heart rate below 50 bpm")
    intervals["flags"] = flags
    rs = r / fs
    rel = lambda k: [round(float(t + w[k]), 3) for t in rs] if k in w else [None] * len(rs)
    timing.update({"p_onsets_s": rel("p_on"), "p_peaks_s": rel("p_peak"), "qrs_onsets_s": rel("qrs_on"),
                   "qrs_offsets_s": rel("qrs_off"), "t_peaks_s": rel("t_peak"), "t_offsets_s": rel("t_end")})
    timing["median_beat"] = {"fs": fs, "zero_index": zero, "waves_s": {k: round(v, 4) for k, v in w.items()}}
    return intervals, timing
