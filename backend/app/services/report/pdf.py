"""One-page-per-study PDF report (ReportLab)."""
from __future__ import annotations

import base64
import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = colors.HexColor("#14202b")
MUTED = colors.HexColor("#5b6b7a")
ACCENT = colors.HexColor("#0f6f8f")
WARN = colors.HexColor("#b4441f")

MODALITY = {"ECG": "12-lead ECG", "CXR": "Chest X-ray", "CT": "CT, 3D body segmentation", "VITALS": "Camera vital signs"}


def _styles():
    ss = getSampleStyleSheet()
    return {
        "h1": ParagraphStyle("h1", parent=ss["Title"], fontSize=17, textColor=INK, alignment=0, spaceAfter=2),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11.5, textColor=ACCENT, spaceBefore=8, spaceAfter=4),
        "p": ParagraphStyle("p", parent=ss["BodyText"], fontSize=9.2, leading=12.5, textColor=INK),
        "small": ParagraphStyle("s", parent=ss["BodyText"], fontSize=7.8, leading=10, textColor=MUTED),
    }


def _table(rows, widths, header=True):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [("FONTSIZE", (0, 0), (-1, -1), 8.6), ("TEXTCOLOR", (0, 0), (-1, -1), INK),
             ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#d5dde4")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style += [("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3f6"))]
    t.setStyle(TableStyle(style))
    return t


def _img(data_url: str, width_mm: float):
    raw = base64.b64decode(data_url.split(",", 1)[1])
    im = Image(io.BytesIO(raw))
    ratio = im.imageHeight / im.imageWidth
    im.drawWidth, im.drawHeight = width_mm * mm, width_mm * mm * ratio
    return im


def build_report(study: dict, patient: dict | None) -> bytes:
    S = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                            bottomMargin=14 * mm, title=f"Study {study['id']}", author="See your Life X-ray 2.0")
    r = study["result"]
    el = [Paragraph("See your Life X-ray 2.0 - Analysis report", S["h1"]),
          Paragraph(f"{MODALITY.get(study['modality'], study['modality'])} &middot; study #{study['id']} &middot; "
                    f"generated {datetime.now().strftime('%Y-%m-%d %H:%M')}", S["small"]), Spacer(1, 6)]
    pinfo = [["Patient record", patient["mrn"] if patient else "not linked"],
             ["Name", (patient or {}).get("display_name") or "-"],
             ["Sex / birth year", f"{(patient or {}).get('sex') or '-'} / {(patient or {}).get('birth_year') or '-'}"],
             ["Input", study["input_name"]], ["Analysed", (study.get("finished_at") or "")[:19].replace("T", " ")],
             ["Clinician review", f"{study['review']['status']}" + (f" by {study['review']['reviewer']}" if study['review']['reviewer'] else "")]]
    el.append(_table(pinfo, [45 * mm, 130 * mm], header=False))
    el.append(Paragraph("Summary", S["h2"]))
    el.append(Paragraph(study["summary"].get("headline", ""), S["p"]))

    if study["modality"] == "ECG":
        iv = r["intervals"]
        el.append(Paragraph("Measurements", S["h2"]))
        el.append(_table([["Heart rate", "PR", "QRS", "QT", "QTc (Bazett)", "RR SD"],
                          [f"{iv.get('heart_rate_bpm', '-')} bpm", f"{iv.get('pr_ms', '-')} ms", f"{iv.get('qrs_ms', '-')} ms",
                           f"{iv.get('qt_ms', '-')} ms", f"{iv.get('qtc_ms', '-')} ms", f"{iv.get('rr_sd_ms', '-')} ms"]],
                         [29 * mm] * 6))
        for fl in iv.get("flags", []):
            el.append(Paragraph(f"&bull; {fl}", S["p"]))
        el.append(Paragraph(f"AI findings ({r['model']['name']})", S["h2"]))
        rows = [["Finding", "Score", "Result"]] + [[d["label"], f"{d['score']:.2f}", "positive" if d["positive"] else "-"]
                                                 for d in r["diagnosis"]]
        if r.get("rhythm"):
            rows += [[f"Rhythm: {d['label']}", f"{d['score']:.2f}", "positive" if d["positive"] else "-"]
                     for d in r["rhythm"][:4]]
        el.append(_table(rows, [110 * mm, 25 * mm, 40 * mm]))
        bad = [q["lead"] for q in r["quality"] if q["status"] != "good"]
        el.append(Paragraph("Signal quality: " + ("all leads good" if not bad else "check leads " + ", ".join(bad)), S["small"]))
    elif study["modality"] == "CXR" and not r["quality"]["is_chest_xray"]:
        el.append(_img(r["image_png"], 56))
        el.append(Paragraph("The uploaded image did not pass the chest X-ray quality check, so no findings or "
                            "measurements are reported.", S["p"]))
    elif study["modality"] == "CXR":
        el.append(Paragraph("Images", S["h2"]))
        imgs = [_img(r["image_png"], 56), _img(r["anatomy"]["overlay_png"], 56)]
        if r["heatmaps"]:
            imgs.append(_img(r["heatmaps"][0]["png"], 56))
        el.append(Table([imgs], hAlign="LEFT"))
        el.append(Paragraph("Original &middot; anatomy outlines &middot; heatmap of the top finding", S["small"]))
        m = r["measurements"]
        el.append(Paragraph("Measurements", S["h2"]))
        el.append(_table([["Cardiothoracic ratio", "Left/right lung area", "Image check"],
                          [f"{m.get('ctr', '-')}", f"{m.get('lung_area_ratio_left_right', '-')}",
                           "chest X-ray" if r["quality"]["is_chest_xray"] else "NOT a chest X-ray"]],
                         [60 * mm, 60 * mm, 55 * mm]))
        el.append(Paragraph("AI findings (DenseNet-121; 0.70+ likely, 0.50-0.70 possible)", S["h2"]))
        tier = {"high": "likely", "possible": "possible"}
        rows = [["Finding", "Score", "Result"]] + [[f["label"], f"{f['score']:.2f}", tier.get(f.get("flag"), "-")]
                                                     for f in r["findings"][:10]]
        el.append(_table(rows, [110 * mm, 30 * mm, 35 * mm]))
    elif study["modality"] == "CT":
        el.append(Paragraph("Screening measures", S["h2"]))
        rows = [["Measure", "Value", "Status", "Rule"]] + [
            [x["title"], f"{x['value']} {x['unit']}", x["status"], Paragraph(x["rule"], S["small"])] for x in r["screening"]]
        el.append(_table(rows, [42 * mm, 25 * mm, 20 * mm, 88 * mm]))
        el.append(Paragraph("Body systems found", S["h2"]))
        rows = [["System", "Structures", "Volume (mL)"]] + [[x["name"], x["count"], x["volume_ml"]] for x in r["systems"]]
        el.append(_table(rows, [80 * mm, 40 * mm, 55 * mm]))
        el.append(Spacer(1, 4))
        el.append(Table([[_img(r["previews"]["axial"], 80), _img(r["previews"]["coronal"], 80)]], hAlign="LEFT"))
    elif study["modality"] == "VITALS":
        el.append(Paragraph("Measurements", S["h2"]))
        el.append(_table([["Pulse", "Breathing", "Signal quality", "SNR", "Method"],
                          [f"{r.get('heart_rate_bpm') or '-'} bpm", f"{r.get('respiration_rate_bpm') or '-'} /min",
                           r["quality"], f"{r['snr_db']} dB", r["method"].upper()]], [35 * mm] * 5))
        el.append(Paragraph(r["note"], S["small"]))

    if study["review"]["note"]:
        el.append(Paragraph("Clinician note", S["h2"]))
        el.append(Paragraph(study["review"]["note"], S["p"]))
    el.append(Spacer(1, 10))
    el.append(Paragraph("This report was produced by AI software for research and clinical decision support. "
                        "It is not a diagnosis and must be reviewed by a qualified clinician. "
                        "See your Life X-ray 2.0 is not a certified medical device.", S["small"]))
    doc.build(el)
    return buf.getvalue()
