import numpy as np

from app.services.ct.analyzer import screening, structure_table, system_of
from app.services.xray.analyzer import measurements


def test_cardiothoracic_ratio_from_masks():
    heart = np.zeros((100, 100), bool); heart[40:70, 35:65] = True       # 29 px wide span
    left = np.zeros_like(heart); left[20:80, 55:90] = True
    right = np.zeros_like(heart); right[20:80, 10:45] = True
    m = measurements({"Heart": heart, "Left Lung": left, "Right Lung": right})
    assert m["heart_width_px"] == 29 and m["thorax_width_px"] == 79
    assert abs(m["ctr"] - 29 / 79) < 1e-3
    assert m["lung_area_ratio_left_right"] == 1.0


def test_measurements_survive_missing_heart():
    lungs = np.zeros((50, 50), bool); lungs[10:40, 5:45] = True
    m = measurements({"Heart": np.zeros_like(lungs), "Left Lung": lungs, "Right Lung": lungs})
    assert "ctr" not in m


def test_system_mapping():
    assert system_of("vertebrae_L1") == "bone"
    assert system_of("rib_left_3") == "bone"
    assert system_of("gluteus_maximus_left") == "muscle"
    assert system_of("aorta") == "vessel_artery"
    assert system_of("inferior_vena_cava") == "vessel_vein"
    assert system_of("heart") == "heart"
    assert system_of("liver") == "digestive"
    assert system_of("kidney_left") == "urinary"


def test_volumes_and_spleen_screening():
    names = {1: "spleen", 2: "liver"}
    seg = np.zeros((40, 40, 40), np.int16)
    seg[0:20, 0:20, 0:20] = 1          # 8000 voxels of 2x2x2 mm = 64 mL... scaled below
    seg[20:40, 20:40, 0:30] = 2
    ct = np.where(seg == 2, 30.0, 50.0).astype(np.float32)
    zooms = (4.0, 4.0, 4.0)            # 64 uL per voxel -> spleen 512 mL
    table = structure_table(ct, seg, zooms, names)
    spleen = next(r for r in table if r["name"] == "spleen")
    assert spleen["volume_ml"] == 512.0
    s = {x["title"]: x for x in screening(ct, seg, names, table, zooms)}
    assert s["Spleen volume"]["status"] == "attention"
    assert s["Liver density"]["status"] == "attention"     # 30 HU < 40 HU


def test_xray_summary_only_flags_high_findings():
    from app.services.summaries import summarize_xray
    base = {"quality": {"is_chest_xray": True}, "measurements": {"ctr": 0.48}}
    s, flagged = summarize_xray({**base, "findings": [{"name": "Mass", "score": 0.6, "flag": "possible"}]})
    assert not flagged and s["possible"] == ["Mass"] and s["findings"] == []
    s, flagged = summarize_xray({**base, "findings": [{"name": "Effusion", "score": 0.8, "flag": "high"}]})
    assert flagged and s["headline"].startswith("Likely Effusion")
    s, flagged = summarize_xray({"quality": {"is_chest_xray": False}, "measurements": {}, "findings": []})
    assert flagged and "rejected" in s["headline"]
