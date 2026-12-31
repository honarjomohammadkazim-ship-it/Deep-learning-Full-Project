"""HTTP API. Every analysis becomes a Study linked (optionally) to a Patient."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core import engines
from ..core.config import ENABLE, MAX_UPLOAD_MB, SAMPLES, WEIGHTS
from ..core.db import AuditEvent, Patient, Study, audit, get_session, now
from ..services import summaries

router = APIRouter(prefix="/api")


# ------------------------------------------------------------------ helpers
def _safe_name(name: str) -> str:
    base = Path(name or "upload").name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base)[:120] or "upload"


async def _read(upload: UploadFile) -> bytes:
    data = await upload.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    return data


def _patient_or_none(s: Session, patient_id: int | None) -> Patient | None:
    if patient_id in (None, 0):
        return None
    p = s.get(Patient, patient_id)
    if p is None:
        raise HTTPException(404, "Patient not found.")
    return p


def _new_study(s: Session, modality: str, patient: Patient | None, input_name: str, status="running") -> Study:
    st = Study(modality=modality, patient_id=patient.id if patient else None, input_name=input_name, status=status)
    s.add(st)
    s.commit()
    return st


def _finish(s: Session, st: Study, result: dict, summarize) -> dict:
    engines.save_result(st.id, result)
    st.summary, st.flagged = summarize(result)
    st.status, st.finished_at = "done", now()
    s.commit()
    audit(s, "analysis_done", st.modality, st.patient_id, st.id)
    return study_out(st, result)


def _fail(s: Session, st: Study, e: Exception, code=422):
    st.status, st.error, st.finished_at = "failed", str(e), now()
    s.commit()
    raise HTTPException(code, str(e))


def study_out(st: Study, result: dict | None = None) -> dict:
    return {
        "id": st.id, "modality": st.modality, "status": st.status, "patient_id": st.patient_id,
        "patient_mrn": st.patient.mrn if st.patient else None, "input_name": st.input_name,
        "summary": st.summary or {}, "flagged": bool(st.flagged), "error": st.error or "",
        "created_at": st.created_at.isoformat() if st.created_at else None,
        "finished_at": st.finished_at.isoformat() if st.finished_at else None,
        "review": {"status": st.review_status, "note": st.review_note, "reviewer": st.reviewer,
                   "at": st.reviewed_at.isoformat() if st.reviewed_at else None},
        "queue_position": engines.ct_queue_position(st.id) if st.status == "queued" else 0,
        "result": result,
    }


def _require(module: str):
    if not ENABLE.get(module, True):
        raise HTTPException(503, f"The {module} module is switched off on this server.")


# ------------------------------------------------------------------ system
@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/system")
def system_info():
    def metrics(run: str):
        f = WEIGHTS / run / "result.json"
        if not f.exists():
            return None
        r = json.loads(f.read_text())
        return {"model": r["model"], "test_macro_auc": r["test"]["macro_auc"], "test_macro_f1": r["test"]["macro_f1"],
                "classes": r["classes"], "per_class": {k: {"auc": v["auc"], "sensitivity": v["sensitivity"],
                                                           "specificity": v["specificity"]}
                                                       for k, v in r["test"]["per_class"].items()}}
    return {
        "name": "See your Life X-ray 2.0", "modules": ENABLE,
        "ecg": {"diagnosis": metrics("ecg_superclass"), "rhythm": metrics("ecg_rhythm"),
                "data": "PTB-XL v1.0.3 (21,799 ECGs, 18,869 patients), test fold 10"},
        "xray": {"model": "DenseNet-121, TorchXRayVision 'all' weights; PSPNet anatomy (ChestX-Det)"},
        "ct": {"model": "TotalSegmentator v2 (nnU-Net), 117 structures"},
        "vitals": {"methods": ["POS", "CHROM", "GREEN"]},
        "intended_use": "Research and clinical decision support under the supervision of a qualified clinician. "
                        "Not a certified medical device.",
    }


# ------------------------------------------------------------------ patients
class PatientIn(BaseModel):
    mrn: str = Field(min_length=1, max_length=64)
    display_name: str = ""
    sex: str = ""
    birth_year: int | None = None
    notes: str = ""


def patient_out(p: Patient) -> dict:
    return {"id": p.id, "mrn": p.mrn, "display_name": p.display_name, "sex": p.sex, "birth_year": p.birth_year,
            "notes": p.notes, "created_at": p.created_at.isoformat() if p.created_at else None,
            "n_studies": len(p.studies), "n_flagged": sum(1 for s in p.studies if s.flagged)}


@router.get("/patients")
def list_patients(q: str = "", s: Session = Depends(get_session)):
    stmt = select(Patient).order_by(Patient.created_at.desc())
    rows = s.scalars(stmt).all()
    if q:
        ql = q.lower()
        rows = [p for p in rows if ql in p.mrn.lower() or ql in (p.display_name or "").lower()]
    return [patient_out(p) for p in rows]


@router.post("/patients", status_code=201)
def create_patient(body: PatientIn, s: Session = Depends(get_session)):
    if s.scalar(select(Patient).where(Patient.mrn == body.mrn.strip())):
        raise HTTPException(409, "A patient with this record number already exists.")
    p = Patient(**{**body.model_dump(), "mrn": body.mrn.strip()})
    s.add(p)
    s.commit()
    audit(s, "patient_created", body.mrn, p.id)
    return patient_out(p)


@router.get("/patients/{pid}")
def get_patient(pid: int, s: Session = Depends(get_session)):
    p = _patient_or_none(s, pid)
    out = patient_out(p)
    out["studies"] = [study_out(st) for st in sorted(p.studies, key=lambda x: x.created_at, reverse=True)]
    return out


@router.patch("/patients/{pid}")
def update_patient(pid: int, body: PatientIn, s: Session = Depends(get_session)):
    p = _patient_or_none(s, pid)
    for k, v in body.model_dump().items():
        setattr(p, k, v.strip() if isinstance(v, str) and k == "mrn" else v)
    s.commit()
    audit(s, "patient_updated", "", p.id)
    return patient_out(p)


@router.delete("/patients/{pid}", status_code=204)
def delete_patient(pid: int, s: Session = Depends(get_session)):
    p = _patient_or_none(s, pid)
    s.delete(p)
    s.commit()
    audit(s, "patient_deleted", "", pid)
    return Response(status_code=204)


# ------------------------------------------------------------------ studies
@router.get("/studies")
def list_studies(patient_id: int | None = None, modality: str | None = None, flagged: bool | None = None,
                 limit: int = 100, s: Session = Depends(get_session)):
    stmt = select(Study).order_by(Study.created_at.desc()).limit(min(limit, 500))
    if patient_id:
        stmt = stmt.where(Study.patient_id == patient_id)
    if modality:
        stmt = stmt.where(Study.modality == modality.upper())
    if flagged is not None:
        stmt = stmt.where(Study.flagged == flagged)
    return [study_out(st) for st in s.scalars(stmt).all()]


@router.get("/studies/{sid}")
def get_study(sid: int, s: Session = Depends(get_session)):
    st = s.get(Study, sid)
    if st is None:
        raise HTTPException(404, "Study not found.")
    return study_out(st, engines.load_result(sid) if st.status == "done" else None)


class ReviewIn(BaseModel):
    status: str = Field(pattern="^(confirmed|corrected|pending)$")
    note: str = ""
    reviewer: str = Field(min_length=1, max_length=128)


@router.post("/studies/{sid}/review")
def review_study(sid: int, body: ReviewIn, s: Session = Depends(get_session)):
    st = s.get(Study, sid)
    if st is None:
        raise HTTPException(404, "Study not found.")
    st.review_status, st.review_note, st.reviewer, st.reviewed_at = body.status, body.note, body.reviewer, now()
    s.commit()
    audit(s, "study_reviewed", f"{body.status} by {body.reviewer}", st.patient_id, sid)
    return study_out(st)


@router.delete("/studies/{sid}", status_code=204)
def delete_study(sid: int, s: Session = Depends(get_session)):
    st = s.get(Study, sid)
    if st is None:
        raise HTTPException(404, "Study not found.")
    import shutil
    shutil.rmtree(engines.study_dir(sid), ignore_errors=True)
    s.delete(st)
    s.commit()
    audit(s, "study_deleted", "", None, sid)
    return Response(status_code=204)


@router.get("/studies/{sid}/mesh")
def study_mesh(sid: int):
    f = engines.study_dir(sid) / "body.glb"
    if not f.exists():
        raise HTTPException(404, "No 3D model for this study.")
    return FileResponse(f, media_type="model/gltf-binary", filename=f"study_{sid}_body.glb")


@router.get("/studies/{sid}/report.pdf")
def study_report(sid: int, s: Session = Depends(get_session)):
    st = s.get(Study, sid)
    if st is None or st.status != "done":
        raise HTTPException(404, "Report is available once the analysis is finished.")
    from ..services.report.pdf import build_report
    pdf = build_report(study_out(st, engines.load_result(sid)), patient_out(st.patient) if st.patient else None)
    audit(s, "report_exported", "", st.patient_id, sid)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="LifeXray_study_{sid}.pdf"'})


@router.get("/audit")
def audit_log(limit: int = 200, s: Session = Depends(get_session)):
    rows = s.scalars(select(AuditEvent).order_by(AuditEvent.at.desc()).limit(min(limit, 1000))).all()
    return [{"at": a.at.isoformat(), "action": a.action, "patient_id": a.patient_id, "study_id": a.study_id,
             "detail": a.detail} for a in rows]


# ------------------------------------------------------------------ samples
def _samples(kind: str) -> list[dict]:
    idx = SAMPLES / kind / "index.json"
    return json.loads(idx.read_text()) if idx.exists() else []


@router.get("/samples/{kind}")
def list_samples(kind: str):
    if kind not in ("ecg", "xray", "ct"):
        raise HTTPException(404, "Unknown sample type.")
    return _samples(kind)


def _sample_files(kind: str, sample_id: str) -> dict[str, bytes]:
    for smp in _samples(kind):
        if smp["id"] == sample_id:
            return {Path(f).name: (SAMPLES / kind / f).read_bytes() for f in smp["files"]}
    raise HTTPException(404, "Sample not found.")


# ------------------------------------------------------------------ ECG
@router.post("/ecg/analyze")
async def analyze_ecg(files: list[UploadFile] = File(...), patient_id: int | None = Form(None),
                      s: Session = Depends(get_session)):
    _require("ecg")
    data = {_safe_name(f.filename): await _read(f) for f in files}
    return _run_ecg(s, data, patient_id)


@router.post("/ecg/samples/{sample_id}")
def analyze_ecg_sample(sample_id: str, patient_id: int | None = None, s: Session = Depends(get_session)):
    _require("ecg")
    return _run_ecg(s, _sample_files("ecg", sample_id), patient_id, f"sample:{sample_id}")


def _run_ecg(s, data, patient_id, name=None):
    p = _patient_or_none(s, patient_id)
    st = _new_study(s, "ECG", p, name or ", ".join(data))
    d = engines.study_dir(st.id)
    for k, v in data.items():
        (d / k).write_bytes(v)
    try:
        result = engines.get_ecg().analyze(data)
    except (ValueError, KeyError) as e:
        _fail(s, st, e)
    return _finish(s, st, result, summaries.summarize_ecg)


# ------------------------------------------------------------------ X-ray
@router.post("/xray/analyze")
async def analyze_xray(file: UploadFile = File(...), patient_id: int | None = Form(None),
                       s: Session = Depends(get_session)):
    _require("xray")
    data = await _read(file)
    return _run_xray(s, data, _safe_name(file.filename), patient_id)


@router.post("/xray/samples/{sample_id}")
def analyze_xray_sample(sample_id: str, patient_id: int | None = None, s: Session = Depends(get_session)):
    _require("xray")
    files = _sample_files("xray", sample_id)
    name, data = next(iter(files.items()))
    return _run_xray(s, data, name, patient_id, f"sample:{sample_id}")


def _run_xray(s, data, filename, patient_id, label=None):
    from ..services.xray.analyzer import load_image
    p = _patient_or_none(s, patient_id)
    st = _new_study(s, "CXR", p, label or filename)
    (engines.study_dir(st.id) / filename).write_bytes(data)
    try:
        img = load_image(data, filename)
    except Exception as e:
        _fail(s, st, ValueError(f"Could not read the image: {e}"))
    result = engines.get_xray().analyze(img)
    return _finish(s, st, result, summaries.summarize_xray)


# ------------------------------------------------------------------ CT
@router.post("/ct/analyze", status_code=202)
async def analyze_ct(file: UploadFile = File(...), patient_id: int | None = Form(None),
                     s: Session = Depends(get_session)):
    _require("ct")
    name = _safe_name(file.filename)
    if not name.lower().endswith((".nii", ".nii.gz", ".zip")):
        raise HTTPException(400, "Upload a CT as .nii, .nii.gz, or a .zip of DICOM slices.")
    data = await _read(file)
    return _queue_ct(s, data, name, patient_id)


@router.post("/ct/samples/{sample_id}", status_code=202)
def analyze_ct_sample(sample_id: str, patient_id: int | None = None, s: Session = Depends(get_session)):
    _require("ct")
    files = _sample_files("ct", sample_id)
    name, data = next(iter(files.items()))
    return _queue_ct(s, data, name, patient_id)


def _queue_ct(s, data, name, patient_id):
    p = _patient_or_none(s, patient_id)
    st = _new_study(s, "CT", p, name, status="queued")
    (engines.study_dir(st.id) / name).write_bytes(data)
    engines.submit_ct(st.id, name)
    audit(s, "analysis_queued", "CT", st.patient_id, st.id)
    return study_out(st)


# ------------------------------------------------------------------ vitals
class VitalsIn(BaseModel):
    times_s: list[float]
    rgb: list[list[float]]
    method: str = Field(default="pos", pattern="^(pos|chrom|green)$")
    patient_id: int | None = None


@router.post("/vitals/analyze")
def analyze_vitals(body: VitalsIn, s: Session = Depends(get_session)):
    _require("vitals")
    from ..services.vitals.rppg import analyze
    if len(body.times_s) != len(body.rgb):
        raise HTTPException(422, "times_s and rgb must have the same length.")
    p = _patient_or_none(s, body.patient_id)
    st = _new_study(s, "VITALS", p, "camera")
    try:
        result = analyze(body.times_s, body.rgb, body.method)
    except ValueError as e:
        _fail(s, st, e)
    return _finish(s, st, result, summaries.summarize_vitals)


@router.post("/vitals/video")
async def analyze_vitals_video(file: UploadFile = File(...), patient_id: int | None = Form(None),
                               method: str = Form("pos"), s: Session = Depends(get_session)):
    _require("vitals")
    import tempfile
    from ..services.vitals.rppg import analyze, rgb_from_video
    data = await _read(file)
    p = _patient_or_none(s, patient_id)
    st = _new_study(s, "VITALS", p, _safe_name(file.filename))
    with tempfile.NamedTemporaryFile(suffix=Path(_safe_name(file.filename)).suffix or ".mp4") as tmp:
        tmp.write(data)
        tmp.flush()
        times, rgb = rgb_from_video(tmp.name)
    if len(rgb) < 90:
        _fail(s, st, ValueError("No face was found in enough frames of this video."))
    try:
        result = analyze(times, rgb, method if method in ("pos", "chrom", "green") else "pos")
    except ValueError as e:
        _fail(s, st, e)
    return _finish(s, st, result, summaries.summarize_vitals)


# ------------------------------------------------------------------ validation report
@router.get("/validation")
def validation():
    from ..core.config import ROOT
    f = ROOT / "reports" / "validation.json"
    if not f.exists():
        raise HTTPException(404, "No validation report yet.")
    return json.loads(f.read_text())


@router.get("/figures/{name}")
def figure(name: str):
    from ..core.config import ROOT
    f = ROOT / "reports" / "figures" / _safe_name(name)
    if not f.exists() or f.suffix.lower() not in (".png", ".svg"):
        raise HTTPException(404, "Figure not found.")
    return FileResponse(f)
