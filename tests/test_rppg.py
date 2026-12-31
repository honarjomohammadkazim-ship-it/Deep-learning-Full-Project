import numpy as np
import pytest

from app.services.vitals.rppg import analyze


def fake_face(bpm=72, breaths=15, seconds=30, fs=30, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / fs) + rng.normal(0, 0.002, int(seconds * fs))
    pulse = np.sin(2 * np.pi * bpm / 60 * t)
    breath = np.sin(2 * np.pi * breaths / 60 * t)
    base = np.array([150.0, 110.0, 90.0])
    # pulse changes green most (haemoglobin absorption), red and blue less
    rgb = base + np.outer(pulse, [0.25, 0.6, 0.15]) + np.outer(breath, [1.0, 1.2, 0.9]) + rng.normal(0, noise, (len(t), 3))
    rgb += np.outer(np.linspace(0, 3, len(t)), [1, 1, 1])        # slow light drift
    return t, rgb


@pytest.mark.parametrize("bpm", [55, 72, 96, 130])
@pytest.mark.parametrize("method", ["pos", "chrom", "green"])
def test_pulse_is_recovered(bpm, method):
    t, rgb = fake_face(bpm)
    r = analyze(t, rgb, method)
    assert abs(r["heart_rate_bpm"] - bpm) < 3


def test_breathing_rate_is_recovered():
    t, rgb = fake_face(72, breaths=14)
    r = analyze(t, rgb, "pos")
    assert abs(r["respiration_rate_bpm"] - 14) < 3


def test_too_short_recording_is_refused():
    t, rgb = fake_face(seconds=5)
    with pytest.raises(ValueError):
        analyze(t, rgb)


def test_pure_noise_is_not_reported_as_good():
    rng = np.random.default_rng(3)
    t = np.arange(0, 30, 1 / 30)
    rgb = 120 + rng.normal(0, 1, (len(t), 3))
    assert analyze(t, rgb)["quality"] != "good"
