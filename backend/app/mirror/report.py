"""One-page session report for the Anatomy Mirror (poses and reps, posture, pulse and breathing trend)."""
from __future__ import annotations

import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer  # noqa: E402

from ..services.report.pdf import _styles, _table  # noqa: E402

POSTURE_NAMES = {"shoulder_tilt": ("Shoulder tilt", "°", "2° or less"), "hip_tilt": ("Hip tilt", "°", "2° or less"),
                 "head_tilt": ("Head side tilt", "°", "4° or less"),
                 "head_forward": ("Ear-shoulder angle (side)", "°", "50° or more")}
MEASURE_KEYS = ["l_knee", "r_knee", "l_hip", "r_hip", "l_elbow", "r_elbow", "l_shoulder", "r_shoulder", "trunk_lean"]


def _trend_png(vitals: list[dict]) -> bytes | None:
    pts = [v for v in vitals if v.get("bpm") or v.get("rpm")]
    if len(pts) < 2:
        return None
    t0 = vitals[0]["t"]
    fig, ax = plt.subplots(figsize=(6.6, 1.9), dpi=150)
    tb = [(v["t"] - t0, v["bpm"]) for v in vitals if v.get("bpm")]
    tr = [(v["t"] - t0, v["rpm"]) for v in vitals if v.get("rpm")]
    if tb:
        ax.plot(*zip(*tb), "o-", ms=2.5, lw=1.2, color="#c0392b", label="pulse (beats/min)")
    if tr:
        ax.plot(*zip(*tr), "o-", ms=2.5, lw=1.2, color="#1f6f8f", label="breathing (breaths/min)")
    ax.set_xlabel("seconds", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def build_session_report(d: dict) -> bytes:
    S = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                            bottomMargin=14 * mm, title="Anatomy Mirror session", author="See your Life X-ray 3.0")
    el = [Paragraph("Anatomy Mirror - Session report", S["h1"]),
          Paragraph(f"See your Life X-ray 3.0 &middot; generated {datetime.now().strftime('%Y-%m-%d %H:%M')}", S["small"]),
          Spacer(1, 6)]

    poses = d.get("poses") or []
    el.append(Paragraph("Poses and exercises", S["h2"]))
    if poses:
        rows = [["Pose / exercise", "Time held", "Times entered", "Longest hold", "Form score"]]
        for p in poses:
            rows.append([p.get("title", ""), f"{p.get('seconds', 0)} s", str(p.get("times_entered", "")),
                         f"{p.get('longest_hold', 0)} s", "-" if p.get("mean_score") is None else str(p["mean_score"])])
        el.append(_table(rows, [58 * mm, 28 * mm, 28 * mm, 28 * mm, 28 * mm]))
    else:
        el.append(Paragraph("No pose was held long enough to be recognised in this session.", S["p"]))

    if d.get("squats") is not None:
        el.append(Paragraph(f"Squats counted by the temporal phase model (a full cycle down, bottom and up): {int(d['squats'])}.", S["p"]))

    el.append(Paragraph("Standing posture", S["h2"]))
    post = d.get("posture") or {}
    rows = [["Measure", "Value", "App range", "Result"]]
    for k, (name, unit, rng) in POSTURE_NAMES.items():
        r = post.get(k) or {}
        if r.get("value") is None:
            rows.append([name, "-", rng, r.get("reason", "not measured")[:60]])
        else:
            rows.append([name, f"{r['value']}{unit}", rng, "within range" if r.get("ok") else "outside range"])
    el.append(_table(rows, [52 * mm, 24 * mm, 30 * mm, 64 * mm]))

    m = (d.get("measurements") or {}).get("measurements") or {}
    if m:
        el.append(Paragraph("Joint angles while recording (degrees)", S["h2"]))
        rows = [["Angle", "Median", "Range (5-95 %)", "Frames"]]
        for k in MEASURE_KEYS + [k for k in m if k not in MEASURE_KEYS]:
            if k in m:
                v = m[k]
                rows.append([v.get("name", k), f"{v['median']:.0f}", f"{v['p05']:.0f} - {v['p95']:.0f}", str(v["samples"])])
        el.append(_table(rows[:14], [70 * mm, 30 * mm, 40 * mm, 30 * mm]))

    el.append(Paragraph("Pulse and breathing (camera)", S["h2"]))
    vit = d.get("vitals") or []
    bpm = [v["bpm"] for v in vit if v.get("bpm")]
    rpm = [v["rpm"] for v in vit if v.get("rpm")]
    def med(a):
        s = sorted(a)
        return s[len(s) // 2]
    txt = (f"Pulse: median {med(bpm):.0f} beats/min from {len(bpm)} readings. " if bpm else "Pulse: no reliable reading. ")
    txt += (f"Breathing: median {med(rpm):.0f} breaths/min from {len(rpm)} readings." if rpm else "Breathing: no reliable reading.")
    el.append(Paragraph(txt, S["p"]))
    png = _trend_png(vit)
    if png:
        im = Image(io.BytesIO(png))
        im.drawWidth, im.drawHeight = 170 * mm, 170 * mm * im.imageHeight / im.imageWidth
        el.append(im)

    j = d.get("jitter") or {}
    if j.get("raw") is not None:
        el.append(Paragraph(f"Tracking steadiness: jitter at rest {j['raw']:.1f} mm before and {j['out']:.1f} mm after smoothing "
                            f"({d.get('filter', '')}).", S["small"]))
    el.append(Spacer(1, 8))
    el.append(Paragraph("The anatomy shown in the mirror is a reference model fitted to the body, not a scan. Angles come from "
                        "camera-based pose estimation and have errors of several degrees. Camera pulse and breathing are "
                        "estimates for awareness only. This report is not a medical document; a doctor or physiotherapist "
                        "should check anything worrying.", S["small"]))
    doc.build(el)
    return buf.getvalue()
