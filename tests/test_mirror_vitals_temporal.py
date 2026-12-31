"""Camera pulse / breathing on synthetic signals, and the temporal phase model plumbing."""
import numpy as np
import pytest

from app.mirror import temporal, vitals


def skin_trace(bpm, seconds=20, fs=30.0, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / fs)
    pulse = np.sin(2 * np.pi * bpm / 60 * t)
    # blood volume changes absorb green most (the shape POS / CHROM look for)
    rgb = np.stack([150 + 0.25 * pulse, 100 + 0.6 * pulse, 85 + 0.15 * pulse], 1) + rng.normal(0, noise, (len(t), 3))
    return t, rgb


@pytest.mark.parametrize("bpm", [58, 75, 96])
def test_pulse_found_in_synthetic_skin_colour(bpm):
    t, rgb = skin_trace(bpm)
    r = vitals.pulse(t.tolist(), rgb.tolist())
    assert r["bpm"] is not None and abs(r["bpm"] - bpm) <= 3


def test_pulse_refused_for_noise_and_dark_face():
    rng = np.random.default_rng(1)
    t = np.arange(0, 20, 1 / 30)
    noise = 120 + rng.normal(0, 2, (len(t), 3))
    assert vitals.pulse(t.tolist(), noise.tolist())["bpm"] is None
    dark = np.full((len(t), 3), 15.0)
    assert "dark" in vitals.pulse(t.tolist(), dark.tolist())["reason"]


def test_breathing_from_shoulder_motion():
    t = np.arange(0, 30, 1 / 30)
    y = 1.40 + 0.004 * np.sin(2 * np.pi * 15 / 60 * t) + np.random.default_rng(2).normal(0, 0.0004, len(t))
    r = vitals.breathing(t.tolist(), y.tolist())
    assert r["rpm"] is not None and abs(r["rpm"] - 15) <= 2


def test_breathing_refused_when_moving():
    t = np.arange(0, 30, 1 / 30)
    y = 1.4 + 0.2 * np.sin(2 * np.pi * 0.5 * t)
    assert vitals.breathing(t.tolist(), y.tolist())["rpm"] is None


@pytest.mark.parametrize("kind", ["mlp", "cnn", "gru", "tcn", "transformer"])
def test_every_temporal_model_maps_a_window_to_four_phases(kind):
    import torch
    model = temporal.build(kind)
    model.eval()
    out = model(torch.randn(3, temporal.WINDOW, temporal.FEATURES))
    assert out.shape == (3, len(temporal.PHASES))


def test_tcn_and_transformer_are_causal():
    """Changing the last frame must not change what the model says about an earlier time point."""
    import torch
    for kind in ("tcn", "transformer"):
        model = temporal.build(kind)
        model.eval()
        x = torch.randn(1, temporal.WINDOW, temporal.FEATURES)
        y = x.clone()
        y[:, -1] += 5
        with torch.no_grad():
            a, b = model(x[:, :-1]), model(y[:, :-1])
        assert torch.allclose(a, b)


def test_rep_counter_needs_a_full_cycle():
    c = temporal.RepCounter()
    for p in ["standing", "descending", "bottom", "ascending", "standing"] * 3:
        c.update(p)
    assert c.reps == 3
    for p in ["descending", "standing"]:            # a dip without reaching the bottom is not a repetition
        c.update(p)
    assert c.reps == 3


def test_phase_tracker_runs_on_live_frames(poses):
    model = temporal.build("tcn")
    model.eval()
    info = {"kind": "tcn", "mean": [0.0] * temporal.FEATURES, "std": [1.0] * temporal.FEATURES}
    tracker = temporal.PhaseTracker(model, info)
    out = None
    for i in range(40):
        out = tracker.update(poses["standing"], i / 25)
    assert out["phase"] in temporal.PHASES and out["phase_reps"] == 0
