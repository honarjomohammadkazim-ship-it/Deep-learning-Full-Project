"""Contactless pulse and breathing rate from face video (remote photoplethysmography).

Each heartbeat pushes blood into the skin of the face and changes its colour
very slightly. Averaging the colour of skin areas (forehead and cheeks) over
time gives a pulse wave. Three published methods are implemented:

- GREEN  Verkruysse et al., Optics Express 2008 (green channel only)
- CHROM  de Haan & Jeanne, IEEE TBME 2013 (chrominance)
- POS    Wang et al., IEEE TBME 2017 (plane orthogonal to skin) - default

Input is the mean RGB of the skin region for every frame plus its time stamp.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, detrend, filtfilt, welch

HR_BAND = (0.7, 3.0)       # 42-180 beats per minute
RESP_BAND = (0.1, 0.5)     # 6-30 breaths per minute


def resample_uniform(t: np.ndarray, rgb: np.ndarray, fs: float = 30.0) -> tuple[np.ndarray, float]:
    t = np.asarray(t, dtype=float)
    order = np.argsort(t)
    t, rgb = t[order], np.asarray(rgb, dtype=float)[order]
    keep = np.concatenate([[True], np.diff(t) > 1e-6])
    t, rgb = t[keep], rgb[keep]
    grid = np.arange(t[0], t[-1], 1.0 / fs)
    return np.stack([np.interp(grid, t, rgb[:, c]) for c in range(3)], 1), fs


def _bandpass(x, fs, lo, hi, order=3):
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def green(rgb, fs):
    return _bandpass(detrend(rgb[:, 1]), fs, *HR_BAND)


def chrom(rgb, fs):
    n = rgb / (rgb.mean(0) + 1e-9)
    x = 3 * n[:, 0] - 2 * n[:, 1]
    y = 1.5 * n[:, 0] + n[:, 1] - 1.5 * n[:, 2]
    xf, yf = _bandpass(x, fs, *HR_BAND), _bandpass(y, fs, *HR_BAND)
    alpha = np.std(xf) / (np.std(yf) + 1e-9)
    return xf - alpha * yf


def pos(rgb, fs, win_s: float = 1.6):
    n_win = int(win_s * fs)
    h = np.zeros(len(rgb))
    proj = np.array([[0, 1, -1], [-2, 1, 1]], dtype=float)
    for start in range(0, len(rgb) - n_win + 1):
        c = rgb[start:start + n_win]
        cn = c / (c.mean(0) + 1e-9)
        s = cn @ proj.T
        p = s[:, 0] + (np.std(s[:, 0]) / (np.std(s[:, 1]) + 1e-9)) * s[:, 1]
        h[start:start + n_win] += p - p.mean()
    return _bandpass(h, fs, *HR_BAND)


METHODS = {"pos": pos, "chrom": chrom, "green": green}


def spectrum_rate(sig, fs, band):
    f, p = welch(sig, fs=fs, nperseg=min(len(sig), int(fs * 12)), nfft=max(4096, len(sig)))
    m = (f >= band[0]) & (f <= band[1])
    if not m.any():
        return None, 0.0, f, p
    fb, pb = f[m], p[m]
    k = int(np.argmax(pb))
    peak = fb[k]
    # signal-to-noise ratio (de Haan 2013): power near the peak and its harmonic vs the rest
    near = (np.abs(fb - peak) < 0.1) | (np.abs(fb - 2 * peak) < 0.2)
    snr = 10 * np.log10(pb[near].sum() / (pb[~near].sum() + 1e-12) + 1e-12)
    return float(peak * 60), float(snr), f, p


def analyze(times_s, rgb, method: str = "pos") -> dict:
    rgb = np.asarray(rgb, dtype=float)
    if len(rgb) < 90:
        raise ValueError("Need at least 3 seconds of face video.")
    uni, fs = resample_uniform(np.asarray(times_s), rgb)
    duration = len(uni) / fs
    if duration < 8:
        raise ValueError("Record at least 8 seconds for a stable reading (20-30 s is better).")
    pulse = METHODS[method](uni, fs)
    hr, snr, f, p = spectrum_rate(pulse, fs, HR_BAND)

    # breathing: slow changes of the raw skin colour signal
    base = detrend(uni / uni.mean(0), axis=0)
    resp_sig = _bandpass(base[:, 1] - base[:, 1].mean(), fs, *RESP_BAND, order=2) if duration >= 15 else None
    rr = rsnr = None
    if resp_sig is not None:
        rr, rsnr, _, _ = spectrum_rate(resp_sig, fs, RESP_BAND)

    # heart rate over time (10 s windows, 1 s step) to show stability
    trend = []
    w = int(10 * fs)
    for s in range(0, max(len(pulse) - w, 0) + 1, int(fs)):
        h, q, _, _ = spectrum_rate(pulse[s:s + w], fs, HR_BAND)
        trend.append({"t": round((s + w / 2) / fs, 1), "bpm": round(h, 1) if h else None, "snr_db": round(q, 1)})
    bpms = [x["bpm"] for x in trend if x["bpm"]]
    stable = float(np.std(bpms)) if len(bpms) > 2 else None

    quality = "good" if snr > 3 and (stable is None or stable < 6) else "fair" if snr > 0 else "poor"
    others = {}
    for name, fn in METHODS.items():
        if name != method:
            h2, s2, _, _ = spectrum_rate(fn(uni, fs), fs, HR_BAND)
            others[name] = {"bpm": round(h2, 1) if h2 else None, "snr_db": round(s2, 1)}
    m = (f >= 0.5) & (f <= 3.5)
    step = max(1, int(fs / 15))
    return {
        "method": method, "duration_s": round(duration, 1), "fs": fs,
        "heart_rate_bpm": round(hr, 1) if hr else None, "snr_db": round(snr, 1), "quality": quality,
        "hr_stability_bpm_sd": round(stable, 1) if stable is not None else None,
        "respiration_rate_bpm": round(rr, 1) if rr else None,
        "respiration_snr_db": round(rsnr, 1) if rsnr is not None else None,
        "pulse_wave": {"fs": fs / step, "values": np.round(pulse[::step] / (np.std(pulse) + 1e-9), 3).tolist()},
        "spectrum": {"bpm": np.round(f[m] * 60, 1).tolist(), "power": np.round(p[m] / (p[m].max() + 1e-12), 4).tolist()},
        "trend": trend, "other_methods": others,
        "note": "Camera-based estimate for screening and wellness use. Confirm with a pulse oximeter or ECG.",
    }


def rgb_from_video(path: str, max_seconds: float = 60.0) -> tuple[list[float], list[list[float]]]:
    """Server-side path for an uploaded video: detect the face, average forehead and cheek skin."""
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    times, rgb, box, i = [], [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok or i / fps > max_seconds:
            break
        if box is None or i % 15 == 0:                     # re-detect twice a second
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
            if len(faces):
                box = max(faces, key=lambda b: b[2] * b[3])
        if box is not None:
            x, y, w, h = box
            rois = [frame[y + int(0.08 * h):y + int(0.25 * h), x + int(0.3 * w):x + int(0.7 * w)],     # forehead
                    frame[y + int(0.45 * h):y + int(0.7 * h), x + int(0.12 * w):x + int(0.35 * w)],    # left cheek
                    frame[y + int(0.45 * h):y + int(0.7 * h), x + int(0.65 * w):x + int(0.88 * w)]]    # right cheek
            px = np.concatenate([r.reshape(-1, 3) for r in rois if r.size])
            if len(px):
                b, g, r = px.mean(0)
                times.append(i / fps)
                rgb.append([float(r), float(g), float(b)])
        i += 1
    cap.release()
    return times, rgb
