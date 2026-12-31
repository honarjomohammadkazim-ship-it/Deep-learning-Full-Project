"""Temporal deep models for the Anatomy Mirror, trained and compared on the Dual-View Squat videos.

Task: from the last second of body landmarks (causal, no look-ahead), say the squat phase at the current frame:
standing, descending, bottom or ascending. Repetitions are then counted from the phase sequence.

Reference labels come from an offline analysis of the whole recording: the knee angle is smoothed with a
zero-phase filter (it uses past and future frames) and split into phases by angle and speed; repetitions are
the deep knee-angle minima. The live models never see future frames. The front and side cameras recorded the
same squats, so the two views give an independent check of the reference repetition count.

Evaluation: 5-fold cross-validation by person (4 people per fold, no person in train and test).
Compared: MLP, 1D-CNN, GRU, TCN, Transformer, random forest and gradient boosting on the current frame plus
speed features, a knee-angle threshold rule, and (for reps) the app's pose-classifier counter.
Also: ablations (input smoothing, 2D picture vs 3D world landmarks, window length, mirror augmentation) and a
movement autoencoder tested against synthetic form faults.

    python ml/mirror/temporal/train_temporal.py            # everything (about 30-60 min on 4 CPU cores)
    python ml/mirror/temporal/train_temporal.py --quick    # fewer epochs, for a smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import find_peaks, medfilt, savgol_filter
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

NAMES = {"mlp": "MLP", "cnn": "1D-CNN", "gru": "GRU", "tcn": "TCN", "transformer": "Transformer"}
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))
from app.mirror import features, temporal  # noqa: E402
from app.mirror import landmarks as lm  # noqa: E402

SEQ_DIR = ROOT / "data" / "mirror_raw" / "sequences"
OUT = ROOT / "reports" / "mirror" / "temporal"
RATE, W = temporal.RATE, temporal.WINDOW
PH = temporal.PHASES
FOLDS = [list(range(k * 4 + 1, k * 4 + 5)) for k in range(5)]
DEEP = ["mlp", "cnn", "gru", "tcn", "transformer"]
torch.set_num_threads(4)


# ---------------------------------------------------------------- data

def resample(d):
    """Resample a recording to 30 frames per second (nearest earlier frame) and fill short tracking gaps."""
    t = d["t"]
    grid = np.arange(0, t[-1] + 1e-6, 1 / RATE)
    idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)
    world, image, vis, found = d["world"][idx], d["image"][idx], d["vis"][idx], d["found"][idx]
    last = None
    for i in range(len(grid)):                     # hold the last found pose over gaps
        if found[i]:
            last = i
        elif last is not None:
            world[i], image[i], vis[i] = world[last], image[last], vis[last]
    first = int(np.argmax(found))
    world[:first], image[:first] = world[first], image[first]
    return world.astype(np.float64), image.astype(np.float64), vis


def knee_angle(world):
    a = features.joint_angles(world)
    names = list(lm.ANGLES)
    return (a[:, names.index("left_knee")] + a[:, names.index("right_knee")]) / 2


def depth_signal(image):
    """Ankle-to-hip height in the picture divided by its standing value (1 = standing, lower = deeper).
    The hips and feet are large, well-tracked points, so this is steadier than a 3D knee angle."""
    hy = medfilt(image[:, [23, 24], 1].mean(1), 9)
    ay = medfilt(np.median(image[:, [27, 28, 29, 30], 1], 1), 9)
    h = savgol_filter(ay - hy, 15, 2)
    return np.clip(h / np.percentile(h, 90), 0, 1.3)


def reference(image):
    """Offline (zero-phase, sees the future) phase labels and repetition times from the front camera."""
    r = depth_signal(image)
    v = savgol_filter(r, 15, 2, deriv=1) * RATE
    peaks, _ = find_peaks(-r, prominence=0.12, distance=int(1.0 * RATE))
    peaks = peaks[(r[peaks] < 0.85) & (r[peaks] > 0.1)]
    depth = 1 - np.median(r[peaks]) if len(peaks) else 0.3
    lab = np.zeros(len(r), int)
    for i in range(len(r)):
        near = peaks[np.argmin(np.abs(peaks - i))] if len(peaks) else None
        if 1 - r[i] < 0.25 * depth:
            lab[i] = 0
        elif near is not None and abs(near - i) < 2 * RATE and r[i] < r[near] + 0.15 * depth:
            lab[i] = 2
        elif v[i] < 0:
            lab[i] = 1
        else:
            lab[i] = 3
    return lab, peaks, r


def align(front_img, side_img, max_lag=150):
    """Lag (in frames) that best matches the side recording to the front one, from hip height in the picture."""
    def z(im):
        s = medfilt(im[:, [23, 24], 1].mean(1), 9)
        return (s - s.mean()) / (s.std() + 1e-9)
    x, y = z(front_img), z(side_img)
    best = (-1.0, 0)
    for lag in range(-max_lag, max_lag + 1):
        i0 = max(0, lag)
        j0 = i0 - lag
        n = min(len(x) - i0, len(y) - j0)
        if n >= 200:
            best = max(best, (float(np.corrcoef(x[i0:i0 + n], y[j0:j0 + n])[0, 1]), lag))
    return best


def one_euro(x, min_cutoff=1.5, beta=0.3, d_cutoff=1.0):
    """One Euro filter along axis 0 (same settings as the live mirror)."""
    def alpha(c):
        tau = 1 / (2 * np.pi * c)
        return 1 / (1 + tau * RATE)
    out = np.empty_like(x)
    prev, dprev = x[0], np.zeros_like(x[0])
    out[0] = prev
    for i in range(1, len(x)):
        dx = (x[i] - prev) * RATE
        dprev = dprev + alpha(d_cutoff) * (dx - dprev)
        c = min_cutoff + beta * np.abs(dprev)
        a = 1 / (1 + 1 / (2 * np.pi * c * (1 / RATE)))
        prev = prev + a * (x[i] - prev)
        out[i] = prev
    return out


def image_features(image, size):
    """2D ablation: picture coordinates (aspect-corrected), centred on the hips and scaled by torso length."""
    p = image[..., :2].copy()
    p[..., 0] *= size[0] / size[1]
    hips = (p[:, 23] + p[:, 24]) / 2
    sh = (p[:, 11] + p[:, 12]) / 2
    torso = np.linalg.norm(sh - hips, axis=1)[:, None, None] + 1e-6
    p = (p - hips[:, None]) / torso
    ang = []
    for a, b, c in lm.ANGLES.values():
        u = p[:, lm.INDEX[a]] - p[:, lm.INDEX[b]]
        w = p[:, lm.INDEX[c]] - p[:, lm.INDEX[b]]
        cos = (u * w).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1) + 1e-9)
        ang.append(np.degrees(np.arccos(np.clip(cos, -1, 1))) / 180)
    return np.hstack([p[:, lm.BODY].reshape(len(p), -1), np.stack(ang, 1)]).astype(np.float32)


def load(log=print):
    """Front recordings are labelled from their own picture; the side recording of the same person gets the
    front labels shifted by the measured time offset (the side camera's own tracking is often poor)."""
    raw = {}
    for f in sorted(SEQ_DIR.glob("*.npz")):
        d = dict(np.load(f))
        world, image, vis = resample(d)
        raw[(int(d["person"]), str(d["view"]))] = (world, image, d["size"])
    for key, (world, image, size) in list(raw.items()):       # start where the person first stands steadily
        if key[1] == "front":
            r = depth_signal(image)
            ok = np.convolve(((r > 0.9) & (r < 1.1)).astype(float), np.ones(15), "valid") == 15
            s0 = int(np.argmax(ok)) if ok.any() else 0
            raw[key] = (world[s0:], image[s0:], size)
    recs, skipped = [], []
    for (person, view), (world, image, size) in sorted(raw.items()):
        if ("front" not in [v for p, v in raw if p == person]):
            continue
        fw, fimg, _ = raw[(person, "front")]
        lab, peaks, r = reference(fimg)
        if view == "side":
            corr, lag = align(fimg, image)
            if corr < 0.85:
                skipped.append((person, round(corr, 2)))
                continue
            j = np.arange(len(world)) + lag                      # side frame j shows the same moment as front frame j+lag
            ok = (j >= 0) & (j < len(lab))
            world, image = world[ok], image[ok]
            lab, r = lab[j[ok]], r[j[ok]]
            peaks = peaks[(peaks - lag >= 0) & (peaks - lag < len(world))] - lag
        recs.append(dict(person=person, view=view, world=world, image=image, size=size,
                         labels=lab, reps=len(peaks), peaks=peaks, knee=r,
                         feat=temporal.frame_features(world),
                         feat_smooth=temporal.frame_features(one_euro(world)),
                         feat_2d=image_features(image, size),
                         feat_mirror=temporal.frame_features(features.mirror(world))))
    if skipped:
        log(f"Side recordings left out (could not be matched in time to the front one): {skipped}")
    return recs


def windows(feat, w=W):
    pad = np.concatenate([np.repeat(feat[:1], w - 1, 0), feat])
    idx = np.arange(len(feat))[:, None] + np.arange(w)[None]
    return pad[idx]


# ---------------------------------------------------------------- deep models

def train_deep(kind, Xtr, ytr, Xva, yva, epochs, w=W, seed=0, hidden=64):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = temporal.build(kind, n_in=Xtr.shape[-1], window=w, hidden=hidden)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-3)
    counts = np.bincount(ytr, minlength=len(PH)) + 1
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor((counts.sum() / counts) ** 0.5, dtype=torch.float32))
    Xtr_t, ytr_t = torch.from_numpy(Xtr).float(), torch.from_numpy(ytr)
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for b in range(0, len(perm), 256):
            i = perm[b:b + 256]
            x = Xtr_t[i] + 0.01 * torch.randn_like(Xtr_t[i])
            opt.zero_grad()
            lossf(model(x), ytr_t[i]).backward()
            opt.step()
        f1 = f1_score(yva, predict(model, Xva), average="macro")
        if f1 > best:
            best, best_state, bad = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 6:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict(model, X, proba=False):
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(X), 2048):
            out.append(torch.softmax(model(torch.from_numpy(X[b:b + 2048]).float()), -1).numpy())
    p = np.concatenate(out)
    return p if proba else p.argmax(1)


def latency_ms(model, n_in, w=W):
    x = torch.randn(1, w, n_in)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        t0 = time.perf_counter()
        for _ in range(50):
            model(x)
    return (time.perf_counter() - t0) / 50 * 1000


# ---------------------------------------------------------------- baselines

def speed_features(feat):
    """Current frame, its change over the last 5 and 15 frames (what a frame-wise model can use)."""
    pad = np.concatenate([np.repeat(feat[:1], 15, 0), feat])
    return np.hstack([feat, feat - pad[10:-5], feat - pad[:-15]])


def rule_phase(world):
    """Causal rule: knee angle with a backward speed estimate (no learning, no look-ahead)."""
    k = one_euro(knee_angle(world)[:, None])[:, 0]
    v = np.concatenate([[0], (k[1:] - k[:-1]) * RATE])
    stand = np.maximum.accumulate(np.where(np.arange(len(k)) < RATE, k, -1e9))
    stand = np.maximum(stand, np.percentile(k[: int(RATE)], 50))
    out = np.where(k > stand - 15, 0, np.where(v < -25, 1, np.where(v > 25, 3, 2)))
    return out


def smooth_labels(p, n=3):
    """Majority over the last n predictions (causal), used before rep counting."""
    out = p.copy()
    for i in range(len(p)):
        out[i] = np.bincount(p[max(0, i - n + 1):i + 1], minlength=len(PH)).argmax()
    return out


def count_reps(pred):
    c = temporal.RepCounter()
    for p in smooth_labels(pred):
        c.update(PH[p])
    return c.reps


def app_counter_reps(rec):
    """The app's current counter: entries into the 'squat' label of the pose classifier + coach state machine."""
    from app.mirror.classifier import PoseClassifier
    from app.mirror.coach import Coach
    coach = Coach(PoseClassifier.load())
    vis = np.ones(33)
    for i, w in enumerate(rec["world"]):
        coach.update(w, vis, i / RATE)
    return dict(coach._entries).get("squat", 0)


# ---------------------------------------------------------------- autoencoder

def faults(world, kind, rng):
    """Synthetic form faults applied to a real squat (only while the knees are bent)."""
    w = world.copy()
    bent = knee_angle(world) < 150
    if kind == "knee_valgus":                     # knees drift towards the midline
        mid = (w[:, 23, 0] + w[:, 24, 0]) / 2
        for j in (25, 26):
            w[bent, j, 0] += (mid[bent] - w[bent, j, 0]) * 0.6
    elif kind == "forward_lean":                  # upper body tips 25 degrees forward around the hips
        a = np.radians(25)
        hip = (w[:, 23] + w[:, 24]) / 2
        for j in [0, 7, 8, 11, 12, 13, 14, 15, 16]:
            r = w[bent, j] - hip[bent]
            y = r[:, 1] * np.cos(a) - r[:, 2] * np.sin(a)
            z = r[:, 1] * np.sin(a) + r[:, 2] * np.cos(a)
            w[bent, j, 1], w[bent, j, 2] = hip[bent, 1] + y, hip[bent, 2] + z
    elif kind == "heel_lift":                     # heels come off the floor by 5 cm
        for j in (29, 30):
            w[bent, j, 1] -= 0.05
        for j in (27, 28):
            w[bent, j, 1] -= 0.03
    elif kind == "hip_shift":                     # weight shifts to one side by 7 cm
        for j in (23, 24, 11, 12, 0, 7, 8, 13, 14, 15, 16):
            w[bent, j, 0] += 0.07
    return w


class AE(torch.nn.Module):
    def __init__(self, n_in, h=32, z=8):
        super().__init__()
        nn = torch.nn
        self.enc = nn.Sequential(nn.Conv1d(n_in, h, 5, padding=2), nn.ReLU(), nn.Conv1d(h, h, 5, stride=2, padding=2),
                                 nn.ReLU(), nn.Conv1d(h, z, 3, padding=1))
        self.dec = nn.Sequential(nn.ConvTranspose1d(z, h, 4, stride=2, padding=1), nn.ReLU(),
                                 nn.Conv1d(h, h, 5, padding=2), nn.ReLU(), nn.Conv1d(h, n_in, 5, padding=2))

    def forward(self, x):
        return self.dec(self.enc(x.transpose(1, 2))).transpose(1, 2)


def autoencoder_study(recs, epochs, mean, std, log, folds=FOLDS):
    rng = np.random.default_rng(0)
    kinds = ["knee_valgus", "forward_lean", "heel_lift", "hip_shift"]
    res = {k: [] for k in kinds}
    for test_people in folds:
        tr = [r for r in recs if r["person"] not in test_people]
        te = [r for r in recs if r["person"] in test_people]
        def wins(feat, step):
            x = (windows(feat, 60)[59::step] - mean) / std
            return x.astype(np.float32)
        Xtr = np.concatenate([wins(r["feat"], 5) for r in tr])
        model = AE(Xtr.shape[-1])
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        X = torch.from_numpy(Xtr)
        for ep in range(epochs):
            perm = torch.randperm(len(X))
            for b in range(0, len(X), 128):
                x = X[perm[b:b + 128]]
                opt.zero_grad()
                ((model(x) - x) ** 2).mean().backward()
                opt.step()
        model.eval()
        def score(x):
            with torch.no_grad():
                t = torch.from_numpy(x)
                return ((model(t) - t) ** 2).mean((1, 2)).numpy()
        for kind in kinds:
            normal, bad = [], []
            for r in te:
                bent = knee_angle(r["world"]) < 150
                keep = windows(bent[:, None].astype(np.float32), 60)[59::10, :, 0].mean(1) > 0.3   # windows with squatting
                n = wins(r["feat"], 10)[keep]
                b = wins(temporal.frame_features(faults(r["world"], kind, rng)), 10)[keep]
                normal.append(score(n)); bad.append(score(b))
            s0, s1 = np.concatenate(normal), np.concatenate(bad)
            res[kind].append(roc_auc_score(np.r_[np.zeros(len(s0)), np.ones(len(s1))], np.r_[s0, s1]))
        log(f"  autoencoder fold {test_people}: " + ", ".join(f"{k} {res[k][-1]:.3f}" for k in kinds))
    return {k: {"auc_mean": float(np.mean(v)), "auc_sd": float(np.std(v)), "folds": [float(a) for a in v]}
            for k, v in res.items()}


# ---------------------------------------------------------------- main

def choose_live(summary):
    """Repetition counting is what the user sees, so the live model is the deep model with the smallest
    repetition error; phase F1 breaks ties."""
    return min(DEEP, key=lambda k: (round(summary["models"][k]["rep_mae"]["mean"], 3), -summary["models"][k]["f1"]["mean"]))


def deploy(recs, summary, prep, mean, std, epochs, log, kind=None):
    """Train the live model again on 16 people (the other 4 decide when to stop) and save it for the app."""
    best = kind or choose_live(summary)
    tr = [r for r in recs if r["person"] not in FOLDS[0]]
    va = [r for r in recs if r["person"] in FOLDS[0]]
    Xtr, ytr = prep(tr, aug=True)
    Xva, yva = prep(va)
    final = train_deep(best, Xtr, ytr, Xva, yva, epochs, seed=0)
    from app.mirror import config
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state": final.state_dict(), "info": {"kind": best, "hidden": 64, "mean": mean.tolist(), "std": std.tolist(),
                "window": W, "rate": RATE}}, temporal.MODEL_PATH)
    sm = summary["models"][best]
    card = {"model": NAMES.get(best, best), "kind": best, "window_s": W / RATE, "f1": sm["f1"]["mean"], "f1_sd": sm["f1"]["sd"],
            "accuracy": sm["acc"]["mean"], "rep_mae": sm["rep_mae"]["mean"], "params": summary["params"][best],
            "latency_ms": round(summary["latency_ms"][best], 2), "method": "5-fold cross-validation by person, 20 people",
            "data": "Dual-View Squat Movement Dataset, front and side cameras",
            "chosen_by": "smallest repetition error, then phase F1"}
    (config.MODEL_DIR / "phase_model.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    log(f"Live model: {best}, saved to {temporal.MODEL_PATH}")
    return card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--deploy-only", action="store_true", help="only retrain and save the live model from saved metrics")
    a = ap.parse_args()
    epochs = 2 if a.quick else 30
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    def log(s):
        print(s, flush=True)
        lines.append(s)

    recs = load(log)
    if a.deploy_only:
        summary = json.loads((OUT / "temporal_metrics.json").read_text(encoding="utf-8"))
        allfeat = np.concatenate([r["feat"] for r in recs])
        mean, std = allfeat.mean(0), allfeat.std(0) + 1e-6

        def prep_only(rs, key="feat", w=W, aug=False):
            X = [windows((r[key] - mean) / std, w)[::2 if aug else 1] for r in rs]
            y = [r["labels"][::2] if aug else r["labels"] for r in rs]
            if aug:
                X += [windows((r["feat_mirror"] - mean) / std, w)[1::2] for r in rs]
                y += [r["labels"][1::2] for r in rs]
            return np.concatenate(X).astype(np.float32), np.concatenate(y)
        summary["deployed"] = deploy(recs, summary, prep_only, mean, std, epochs, log)
        (OUT / "temporal_metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        return
    log(f"{len(recs)} recordings, {sum(len(r['labels']) for r in recs)} frames at 30 per second, "
        f"{len({r['person'] for r in recs})} people")

    # label check: count the reps of each front recording a second way (3D knee angle) and compare
    agree = []
    for r in recs:
        if r["view"] == "front":
            k = savgol_filter(medfilt(knee_angle(r["world"]), 9), 15, 2)
            pk, _ = find_peaks(-k, prominence=30, distance=int(RATE))
            agree.append((r["person"], r["reps"], int(np.sum(k[pk] < np.percentile(k, 90) - 30))))
    exact = sum(f == s for _, f, s in agree)
    log(f"Reference reps (picture hip height) vs 3D knee angle count: same for {exact} of {len(agree)} front recordings; "
        f"counts {[f for _, f, _ in agree]}")

    allfeat = np.concatenate([r["feat"] for r in recs])
    mean, std = allfeat.mean(0), allfeat.std(0) + 1e-6

    all2d = np.concatenate([r["feat_2d"] for r in recs])
    m2, s2 = all2d.mean(0), all2d.std(0) + 1e-6

    def norm(r, key):
        return (r[key] - m2) / s2 if key == "feat_2d" else (r[key] - mean) / std

    def prep(rs, key="feat", w=W, aug=False):
        X = [windows(norm(r, key), w) for r in rs]
        if aug:                                           # training sets: every second window is enough
            X = [x[::2] for x in X]
        y = [r["labels"][::2] if aug else r["labels"] for r in rs]
        if aug:
            X += [windows(norm(r, "feat_mirror"), w)[1::2] for r in rs]
            y += [r["labels"][1::2] for r in rs]
        return np.concatenate(X).astype(np.float32), np.concatenate(y)

    results = {m: {"acc": [], "f1": [], "rep_mae": [], "rep_exact": []} for m in DEEP + ["random_forest", "grad_boost", "rule"]}
    cm_total = {m: np.zeros((4, 4), int) for m in results}
    per_view = {m: {"front": [], "side": []} for m in results}
    rep_rows = []
    params, lat = {}, {}
    example = None

    for fi, test_people in enumerate(FOLDS):
        if a.quick and fi not in (0, 4):
            continue
        val_people = FOLDS[(fi + 1) % 5]
        tr = [r for r in recs if r["person"] not in test_people + val_people]
        va = [r for r in recs if r["person"] in val_people]
        te = [r for r in recs if r["person"] in test_people]
        Xtr, ytr = prep(tr, aug=True)
        Xva, yva = prep(va)
        preds = {}
        for kind in DEEP:
            t0 = time.time()
            model = train_deep(kind, Xtr, ytr, Xva, yva, epochs, seed=fi)
            params[kind] = sum(p.numel() for p in model.parameters())
            lat[kind] = latency_ms(model, Xtr.shape[-1])
            preds[kind] = [predict(model, prep([r])[0]) for r in te]
            log(f"fold {fi + 1} {kind:12s} trained in {time.time() - t0:5.0f} s")
            if kind == "tcn" and fi == 4:
                torch.save({"state": model.state_dict(), "info": {"kind": kind, "hidden": 64, "mean": mean.tolist(),
                            "std": std.tolist(), "window": W, "rate": RATE}}, OUT / "tcn_fold5.pt")
        Str = np.concatenate([speed_features((r["feat"] - mean) / std) for r in tr])
        ytr0 = np.concatenate([r["labels"] for r in tr])
        rf = RandomForestClassifier(300, min_samples_leaf=3, n_jobs=4, random_state=fi, class_weight="balanced").fit(Str, ytr0)
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=fi).fit(Str, ytr0)
        preds["random_forest"] = [rf.predict(speed_features((r["feat"] - mean) / std)) for r in te]
        preds["grad_boost"] = [gb.predict(speed_features((r["feat"] - mean) / std)) for r in te]
        preds["rule"] = [rule_phase(r["world"]) for r in te]
        for m, plist in preds.items():
            y = np.concatenate([r["labels"] for r in te])
            p = np.concatenate(plist)
            results[m]["acc"].append(float((y == p).mean()))
            results[m]["f1"].append(float(f1_score(y, p, average="macro")))
            cm_total[m] += confusion_matrix(y, p, labels=range(4))
            errs = [count_reps(pp) - r["reps"] for pp, r in zip(plist, te)]
            results[m]["rep_mae"].append(float(np.mean(np.abs(errs))))
            results[m]["rep_exact"].append(float(np.mean(np.asarray(errs) == 0)))
            for pp, r in zip(plist, te):
                per_view[m][r["view"]].append(float(f1_score(r["labels"], pp, average="macro")))
        for i, r in enumerate(te):
            rep_rows.append({"person": r["person"], "view": r["view"], "reference": r["reps"],
                             **{m: count_reps(preds[m][i]) for m in preds}})
        if fi == 4:
            r = te[0]
            example = {"knee": r["knee"].tolist(), "ref": r["labels"].tolist(), "tcn": preds["tcn"][0].tolist(),
                       "rule": preds["rule"][0].tolist(), "person": r["person"], "view": r["view"]}
        log("fold %d done: " % (fi + 1) + ", ".join(f"{m} F1 {results[m]['f1'][-1]:.3f}" for m in results))

    # the app's pose-classifier counter was trained on people 1-16, so only 17-20 are a fair test
    app_rows = []
    for r in recs:
        if r["person"] >= 17:
            app_rows.append({"person": r["person"], "view": r["view"], "reference": r["reps"], "app": app_counter_reps(r)})
    tcn_on_same = [row for row in rep_rows if row["person"] >= 17]
    log("App pose-classifier counter on people 17-20: rep MAE %.2f; TCN phase counter on the same videos: %.2f" % (
        np.mean([abs(x["app"] - x["reference"]) for x in app_rows]),
        np.mean([abs(x["tcn"] - x["reference"]) for x in tcn_on_same])))

    # ablations on the TCN
    ablations = {}
    abl_epochs = max(4, epochs // 2) if a.quick else 20
    settings = {
        "main: 3D, 1 s window, mirror augmentation": dict(key="feat", w=W, aug=True),
        "3D, no augmentation": dict(key="feat", w=W, aug=False),
        "3D + One Euro smoothing, no augmentation": dict(key="feat_smooth", w=W, aug=False),
        "2D picture points, no augmentation": dict(key="feat_2d", w=W, aug=False),
        "3D, 0.5 s window": dict(key="feat", w=15, aug=True),
        "3D, 2 s window": dict(key="feat", w=60, aug=True),
    }
    for name, s in settings.items():
        f1s = []
        for fi, test_people in enumerate(FOLDS[:1] if a.quick else FOLDS):
            val_people = FOLDS[(fi + 1) % 5]
            tr = [r for r in recs if r["person"] not in test_people + val_people]
            va = [r for r in recs if r["person"] in val_people]
            te = [r for r in recs if r["person"] in test_people]
            Xtr, ytr = prep(tr, s["key"], s["w"], aug=s["aug"])
            Xva, yva = prep(va, s["key"], s["w"])
            Xte, yte = prep(te, s["key"], s["w"])
            model = train_deep("tcn", Xtr, ytr, Xva, yva, abl_epochs, w=s["w"], seed=fi)
            f1s.append(float(f1_score(yte, predict(model, Xte), average="macro")))
        ablations[name] = {"f1_mean": float(np.mean(f1s)), "f1_sd": float(np.std(f1s)), "folds": f1s}
        log(f"ablation {name:32s} F1 {np.mean(f1s):.3f} ± {np.std(f1s):.3f}")

    ae = autoencoder_study(recs, 2 if a.quick else 25, mean, std, log, FOLDS[:1] if a.quick else FOLDS)

    summary = {
        "task": "squat phase from the last second of landmarks (causal); reps from the phase sequence",
        "data": {"recordings": len(recs), "people": len({r['person'] for r in recs}),
                 "frames": int(sum(len(r["labels"]) for r in recs)), "rate": RATE,
                 "phase_share": {PH[i]: float(np.mean(np.concatenate([r["labels"] for r in recs]) == i)) for i in range(4)}},
        "evaluation": "5-fold cross-validation by person (4 people per fold); mean ± sd over folds",
        "label_check": {"same_count": exact, "recordings": len(agree),
                        "rows": [{"person": p, "hip_height_reps": f, "knee_angle_reps": s} for p, f, s in agree]},
        "models": {m: {k: {"mean": float(np.mean(v)), "sd": float(np.std(v))} for k, v in res.items()}
                   | {"f1_front": float(np.mean(per_view[m]["front"])), "f1_side": float(np.mean(per_view[m]["side"])),
                      "confusion": cm_total[m].tolist()} for m, res in results.items()},
        "params": params, "latency_ms": lat,
        "app_counter": {"rows": app_rows,
                        "rep_mae": float(np.mean([abs(x["app"] - x["reference"]) for x in app_rows])),
                        "tcn_rep_mae_same_videos": float(np.mean([abs(x["tcn"] - x["reference"]) for x in tcn_on_same]))},
        "reps": rep_rows, "ablations": ablations, "autoencoder": ae, "example": example,
    }
    summary["deployed"] = deploy(recs, summary, prep, mean, std, epochs, log)
    (OUT / "temporal_metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (OUT / "temporal_log.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"Saved {OUT / 'temporal_metrics.json'}")


if __name__ == "__main__":
    main()
