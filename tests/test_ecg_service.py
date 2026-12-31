import numpy as np
import neurokit2 as nk

from app.services.ecg.analyzer import LEADS, bandpass, lead_quality, read_ecg, to_12_lead
from app.services.ecg.delineation import measure


def synthetic(hr=72, fs=500, seconds=10):
    return nk.ecg_simulate(duration=seconds, sampling_rate=fs, heart_rate=hr, random_state=1).astype(np.float32)


def test_csv_reader_with_header_and_fs():
    sig = synthetic()
    rows = "\n".join(f"{v:.4f},{v * 1.2:.4f}" for v in sig)
    data = f"# fs=500\nI,II\n{rows}".encode()
    x, fs, names = read_ecg({"rec.csv": data})
    assert fs == 500 and names == ["I", "II"] and x.shape == (len(sig), 2)


def test_limb_leads_are_derived_from_I_and_II():
    sig = synthetic()
    x, present = to_12_lead(np.stack([sig, sig * 1.5], 1), ["I", "II"])
    assert all(present[:6]) and not any(present[6:])
    np.testing.assert_allclose(x[:, LEADS.index("III")], x[:, 1] - x[:, 0], atol=1e-6)


def test_flat_lead_is_reported():
    sig = synthetic()
    x = np.stack([sig] * 12, 1)
    x[:, 3] = 0.0
    q = lead_quality(x, 500)
    assert q[3]["status"] == "flat" and q[0]["status"] == "good"


def test_heart_rate_and_intervals_on_simulated_ecg():
    for hr in (55, 72, 110):
        sig = synthetic(hr)
        iv, timing = measure(bandpass(np.stack([sig, sig * 1.3, sig * 0.4], 1), 500), 500)
        assert abs(iv["heart_rate_bpm"] - hr) < 4, (hr, iv)
        assert len(timing["r_peaks_s"]) >= 8
        assert 60 < iv.get("qrs_ms", 100) < 160


def test_timing_is_ordered_for_the_3d_heart():
    sig = synthetic(70)
    _, t = measure(bandpass(np.stack([sig, sig * 1.3], 1), 500), 500)
    for p, q, tp, te in zip(t["p_onsets_s"], t["qrs_onsets_s"], t["t_peaks_s"], t["t_offsets_s"]):
        if None not in (p, q, tp, te):
            assert p < q < tp < te
