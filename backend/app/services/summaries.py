"""Short summaries stored with each study, used by the worklist and the PDF report."""
from __future__ import annotations


def summarize_ecg(r: dict) -> tuple[dict, bool]:
    pos = [d for d in r["diagnosis"] if d["positive"]]
    rhythm = [d for d in r.get("rhythm", []) if d["positive"]]
    abnormal = [d for d in pos if d["code"] != "NORM"]
    flags = r["intervals"].get("flags", [])
    headline = ", ".join(d["label"] for d in abnormal) or ("Normal ECG" if pos else "No confident finding")
    return ({"headline": headline, "heart_rate_bpm": r["intervals"].get("heart_rate_bpm"),
             "rhythm": rhythm[0]["label"] if rhythm else None, "flags": flags,
             "findings": [d["code"] for d in pos]},
            bool(abnormal or flags or (rhythm and rhythm[0]["code"] not in ("SR",))))


def summarize_xray(r: dict) -> tuple[dict, bool]:
    # op_norm scores cluster near 0.5 on normal films, so only "high" (>= 0.7) findings
    # drive the headline and the flag; 0.5-0.7 is listed as "possible".
    ok = r["quality"]["is_chest_xray"]
    high = [f for f in r["findings"] if ok and f.get("flag") == "high"]
    possible = [f for f in r["findings"] if ok and f.get("flag") == "possible"]
    ctr = r["measurements"].get("ctr")
    if not r["quality"]["is_chest_xray"]:
        headline = "Image rejected: not a frontal chest X-ray"
    elif high:
        headline = "Likely " + ", ".join(f["name"] for f in high[:3])
    elif possible:
        headline = "No high-confidence finding (possible: " + ", ".join(f["name"] for f in possible[:2]) + ")"
    else:
        headline = "No finding above threshold"
    return ({"headline": headline, "ctr": ctr, "findings": [f["name"] for f in high],
             "possible": [f["name"] for f in possible], "is_chest_xray": r["quality"]["is_chest_xray"]},
            bool(high or (ctr and ctr > 0.55) or not r["quality"]["is_chest_xray"]))


def summarize_ct(r: dict) -> tuple[dict, bool]:
    attention = [s for s in r["screening"] if s["status"] == "attention"]
    headline = (", ".join(s["title"] for s in attention) + " outside usual range") if attention else \
        "Screening measures within usual ranges"
    return ({"headline": headline, "structures": len(r["structures"]),
             "attention": [s["title"] for s in attention]}, bool(attention))


def summarize_vitals(r: dict) -> tuple[dict, bool]:
    hr = r.get("heart_rate_bpm")
    headline = f"Pulse {hr:.0f} bpm ({r['quality']} signal)" if hr else "No reliable pulse found"
    flagged = bool(hr and (hr > 100 or hr < 50) and r["quality"] != "poor")
    return ({"headline": headline, "heart_rate_bpm": hr, "respiration_rate_bpm": r.get("respiration_rate_bpm"),
             "quality": r["quality"]}, flagged)
