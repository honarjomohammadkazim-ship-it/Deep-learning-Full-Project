"""Temporal models for the Anatomy Mirror: movement phase of a squat from the last second of body landmarks.

The models only see the past (a causal window), so they can run live. Training and the comparison of
MLP, 1D-CNN, GRU, TCN and Transformer are in ml/mirror/temporal/train_temporal.py.
"""
from __future__ import annotations

import json
from collections import deque

import numpy as np

from . import config, features

PHASES = ["standing", "descending", "bottom", "ascending"]
RATE = 30.0                       # frames per second the models were trained at
WINDOW = 30                       # 1 s
FEATURES = len(features.feature_names("full"))
MODEL_PATH = config.MODEL_DIR / "phase_model.pt"


def frame_features(world):
    """(n, 33, 3) world landmarks -> (n, FEATURES)."""
    return features.extract(world, "full").astype(np.float32)


def build(kind: str, n_in: int = FEATURES, n_out: int = len(PHASES), window: int = WINDOW, hidden: int = 64):
    import torch
    from torch import nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(n_in * window, 256), nn.ReLU(), nn.Dropout(0.2),
                                     nn.Linear(256, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

        def forward(self, x):
            return self.net(x)

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Conv1d(n_in, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
                                     nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
                                     nn.MaxPool1d(2),
                                     nn.Conv1d(hidden, hidden, 3, padding=1), nn.BatchNorm1d(hidden), nn.ReLU())
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden * 2, n_out))

        def forward(self, x):                       # x (B, T, F)
            h = self.net(x.transpose(1, 2))
            return self.head(torch.cat([h.mean(-1), h[..., -1]], 1))

    class GRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(n_in, hidden)
            self.rnn = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=0.1)
            self.head = nn.Linear(hidden, n_out)

        def forward(self, x):
            h, _ = self.rnn(torch.relu(self.inp(x)))
            return self.head(h[:, -1])

    class CausalBlock(nn.Module):
        def __init__(self, c, d):
            super().__init__()
            self.pad = (3 - 1) * d
            self.c1 = nn.Conv1d(c, c, 3, dilation=d)
            self.c2 = nn.Conv1d(c, c, 3, dilation=d)
            self.drop = nn.Dropout(0.1)

        def forward(self, x):
            h = torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0))))
            h = self.drop(torch.relu(self.c2(nn.functional.pad(h, (self.pad, 0)))))
            return torch.relu(x + h)

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(n_in, hidden, 1)
            self.blocks = nn.Sequential(*[CausalBlock(hidden, d) for d in (1, 2, 4, 8)])
            self.head = nn.Linear(hidden, n_out)

        def forward(self, x):
            h = self.blocks(self.inp(x.transpose(1, 2)))
            return self.head(h[..., -1])

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(n_in, hidden)
            self.pos = nn.Parameter(torch.zeros(1, window, hidden))
            layer = nn.TransformerEncoderLayer(hidden, 4, hidden * 2, dropout=0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2)
            self.head = nn.Linear(hidden, n_out)
            mask = torch.triu(torch.full((window, window), float("-inf")), 1)
            self.register_buffer("mask", mask)

        def forward(self, x):
            h = self.inp(x) + self.pos[:, -x.shape[1]:]
            h = self.enc(h, mask=self.mask[:x.shape[1], :x.shape[1]])
            return self.head(h[:, -1])

    return {"mlp": MLP, "cnn": CNN, "gru": GRU, "tcn": TCN, "transformer": Transformer}[kind]()


class RepCounter:
    """Counts a repetition when the phase sequence goes down, reaches the bottom and comes back to standing."""

    def __init__(self):
        self.reps, self._went_down, self._bottom = 0, False, False

    def update(self, phase: str):
        if phase in ("descending", "bottom"):
            self._went_down = True
        if phase == "bottom" or (self._went_down and phase == "ascending"):
            self._bottom = True
        if phase == "standing":
            if self._went_down and self._bottom:
                self.reps += 1
            self._went_down = self._bottom = False
        return self.reps


class PhaseTracker:
    """Live use: keeps the last second of frames (resampled to 30 per second) and runs the saved model."""

    def __init__(self, model, info):
        self.model, self.info = model, info
        self.mean = np.asarray(info["mean"], np.float32)
        self.std = np.asarray(info["std"], np.float32)
        self.reset()

    @classmethod
    def load(cls):
        if not MODEL_PATH.exists():
            return None
        import torch
        blob = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        model = build(blob["info"]["kind"], hidden=blob["info"].get("hidden", 64))
        model.load_state_dict(blob["state"])
        model.eval()
        return cls(model, blob["info"])

    def reset(self):
        self.buf = deque(maxlen=WINDOW)
        self.next_t = None
        self.counter = RepCounter()
        self.phase, self.prob = None, 0.0
        self._last = None

    def update(self, world, t):
        import torch
        f = frame_features(world)[0]
        if self.next_t is None or t - self.next_t > 1.0:
            self.buf.clear()
            self.next_t = t
        while self.next_t <= t:                     # repeat the newest frame to fill the 30 Hz grid
            self.buf.append(f)
            self.next_t += 1.0 / RATE
        if len(self.buf) < WINDOW // 2:
            return None
        x = np.stack(list(self.buf))
        if len(x) < WINDOW:
            x = np.concatenate([np.repeat(x[:1], WINDOW - len(x), 0), x])
        x = (x - self.mean) / self.std
        with torch.no_grad():
            p = torch.softmax(self.model(torch.from_numpy(x[None]).float()), -1)[0].numpy()
        k = int(p.argmax())
        self.phase, self.prob = PHASES[k], float(p[k])
        self.counter.update(self.phase)
        return {"phase": self.phase, "phase_confidence": round(self.prob, 2), "phase_reps": self.counter.reps,
                "phase_model": self.info["kind"].upper()}


def info_text():
    path = config.MODEL_DIR / "phase_model.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
