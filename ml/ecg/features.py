"""Hand-crafted ECG features for the classical machine learning baselines.

Per record: heart rate and RR-interval variability from R peaks in lead II,
per-lead amplitude statistics, spectral band power, and a compact median
heartbeat template for every lead (the shape a cardiologist reads).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

FS = 100


def bandpass(x: np.ndarray, lo=0.5, hi=40.0, fs=FS, order=3) -> np.ndarray:
    b, a = butter(order, [lo / (fs / 2), min(hi / (fs / 2), 0.99)], btype="band")
    return filtfilt(b, a, x, axis=0)


def r_peaks(lead: np.ndarray, fs=FS) -> np.ndarray:
    """Simple Pan-Tompkins style detector: derivative, square, integrate, peak pick."""
    d = np.diff(lead, prepend=lead[0])
    e = np.convolve(d ** 2, np.ones(int(0.12 * fs)) / int(0.12 * fs), mode="same")
    peaks, _ = find_peaks(e, distance=int(0.27 * fs), height=np.percentile(e, 90) * 0.35)
    # move each peak to the largest absolute deflection nearby
    out = []
    for p in peaks:
        a, b = max(p - 8, 0), min(p + 8, len(lead))
        out.append(a + int(np.argmax(np.abs(lead[a:b]))))
    return np.unique(np.array(out, dtype=int))


def record_features(sig: np.ndarray, fs=FS) -> np.ndarray:
    x = bandpass(sig, fs=fs)                         # (T, 12)
    peaks = r_peaks(x[:, 1], fs)
    rr = np.diff(peaks) / fs if len(peaks) > 2 else np.array([1.0])
    hr = 60.0 / rr
    rhythm = [hr.mean(), hr.std(), rr.std() * 1000, np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000 if len(rr) > 2 else 0.0,
              (np.abs(np.diff(rr)) > 0.05).mean() if len(rr) > 2 else 0.0, len(peaks)]

    stats = np.concatenate([x.std(0), x.max(0), x.min(0), np.abs(np.diff(x, axis=0)).mean(0),
                            ((x[:-1] * x[1:]) < 0).mean(0)])

    spec = np.abs(np.fft.rfft(x, axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / fs)
    bands = [(0.5, 4), (4, 10), (10, 20), (20, 40)]
    bp = np.concatenate([spec[(f >= a) & (f < b)].sum(0) for a, b in bands]) / (spec.sum(0).repeat(4) + 1e-9)

    # median beat: 250 ms before to 450 ms after R, every 4th sample
    pre, post = int(0.25 * fs), int(0.45 * fs)
    beats = [x[p - pre:p + post] for p in peaks if p - pre >= 0 and p + post <= len(x)]
    if beats:
        template = np.median(np.stack(beats), 0)[::4]          # (18, 12)
    else:
        template = np.zeros(((pre + post + 3) // 4, 12))
    return np.concatenate([rhythm, stats, bp, template.T.ravel()]).astype(np.float32)


def batch_features(X: np.ndarray) -> np.ndarray:
    return np.stack([record_features(s) for s in X])
