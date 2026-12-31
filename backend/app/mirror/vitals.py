"""Live pulse and breathing for the Anatomy Mirror.

Pulse: remote photoplethysmography on the mean skin colour of the face (POS, with CHROM as a
cross-check), the same code as the Clinical Assistant's camera page.
Breathing: the up-and-down motion of the shoulders (from the body landmarks) in the 6-30
breaths per minute band, with the slow colour change of the face as a second source.

A value is only returned when the signal is good enough; otherwise the reason is returned.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import detrend, find_peaks

from ..services.vitals import rppg

MIN_PULSE_S = 10.0
MIN_BREATH_S = 15.0
METHOD_AGREE_BPM = 8.0


def _uniform(t, y, fs=30.0):
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    order = np.argsort(t)
    t, y = t[order], y[order]
    keep = np.concatenate([[True], np.diff(t) > 1e-6])
    t, y = t[keep], y[keep]
    grid = np.arange(t[0], t[-1], 1.0 / fs)
    return grid, np.interp(grid, t, y), fs


def pulse(t, rgb) -> dict:
    t = np.asarray(t, float)
    if len(t) < 60 or t[-1] - t[0] < MIN_PULSE_S:
        need = max(0.0, MIN_PULSE_S - (t[-1] - t[0] if len(t) else 0))
        return {"bpm": None, "reason": f"Measuring… keep your face still for {need:.0f} more seconds."}
    rgb = np.asarray(rgb, float)
    if rgb.shape[1:] != (3,) or not np.isfinite(rgb).all():
        raise ValueError("rgb must be a list of [r, g, b]")
    if rgb.mean() < 40:
        return {"bpm": None, "reason": "Face too dark. Add light in front of you."}
    if rgb.max() > 250:
        return {"bpm": None, "reason": "Face over-exposed. Reduce the light or move away from the window."}
    r = rppg.analyze(t, rgb, "pos")
    chrom = r["other_methods"].get("chrom", {}).get("bpm")
    out = {"bpm": r["heart_rate_bpm"], "snr_db": r["snr_db"], "quality": r["quality"], "chrom_bpm": chrom,
           "stability_sd": r["hr_stability_bpm_sd"], "duration_s": r["duration_s"],
           "wave": r["pulse_wave"]["values"][-int(r["pulse_wave"]["fs"] * 8):], "wave_fs": r["pulse_wave"]["fs"]}
    if r["quality"] == "poor":
        out.update(bpm=None, reason="Signal too weak. Keep still, face the camera, use even light.")
    elif chrom is not None and r["heart_rate_bpm"] is not None and abs(chrom - r["heart_rate_bpm"]) > METHOD_AGREE_BPM:
        out.update(bpm=None, reason=f"Two methods disagree (POS {r['heart_rate_bpm']:.0f}, CHROM {chrom:.0f}). Keep still.")
    else:
        # beat times from the pulse wave, so the 3D heart can follow the real rhythm
        uni, fs = rppg.resample_uniform(t, rgb)
        wave = rppg.pos(uni, fs)
        dist = int(fs * 60 / min(180, r["heart_rate_bpm"] * 1.4))
        peaks, _ = find_peaks(wave, distance=max(dist, 1))
        out["beats"] = [round(float(t.min() + p / fs), 3) for p in peaks[-6:]]
    return out


def breathing(motion_t, motion, t=None, rgb=None) -> dict:
    res = {"rpm": None, "source": None}
    if len(motion_t) >= 60 and motion_t[-1] - motion_t[0] >= MIN_BREATH_S:
        grid, y, fs = _uniform(motion_t, motion)
        y = detrend(y)
        if np.std(y) > 0.03:                   # more than 3 cm of shoulder movement: the person is moving
            return {"rpm": None, "reason": "Too much body movement. Stand still to measure breathing."}
        sig = rppg._bandpass(y, fs, *rppg.RESP_BAND, order=2)
        rpm, snr, _, _ = rppg.spectrum_rate(sig, fs, rppg.RESP_BAND)
        res.update(motion_rpm=round(rpm, 1) if rpm else None, motion_snr_db=round(snr, 1))
        if rpm and snr > 1.0:
            res.update(rpm=round(rpm, 1), source="shoulder motion", snr_db=round(snr, 1))
    if t is not None and len(t) >= 90 and t[-1] - t[0] >= MIN_BREATH_S:
        try:
            r = rppg.analyze(t, rgb, "pos")
            res["colour_rpm"] = r["respiration_rate_bpm"]
            if res["rpm"] is None and r["respiration_rate_bpm"] and (r["respiration_snr_db"] or 0) > 1.0:
                res.update(rpm=r["respiration_rate_bpm"], source="face colour", snr_db=r["respiration_snr_db"])
        except ValueError:
            pass
    if res["rpm"] is None and "reason" not in res:
        span = (motion_t[-1] - motion_t[0]) if len(motion_t) > 1 else 0
        res["reason"] = (f"Measuring… stand still for {MIN_BREATH_S - span:.0f} more seconds."
                         if span < MIN_BREATH_S else "Breathing signal too weak. Stand still, shoulders visible.")
    return res


def live_vitals(t, rgb, motion_t, motion) -> dict:
    out = {"pulse": pulse(t, rgb) if len(t) else {"bpm": None, "reason": "Face not found. Face the camera."}}
    out["breathing"] = breathing(motion_t, motion, t if len(t) else None, rgb if len(t) else None)
    out["note"] = "Camera estimate for awareness only. Confirm with a pulse oximeter."
    return out
