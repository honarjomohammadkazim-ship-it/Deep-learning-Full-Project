"""Loads each AI engine once, on first use, and runs long jobs (CT) in a worker thread."""
from __future__ import annotations

import json
import queue
import threading
import traceback
from pathlib import Path

from .config import STORAGE, WEIGHTS, CT_FAST
from .db import SessionLocal, Study, audit, now

_lock = threading.Lock()
_engines: dict = {}


def get_ecg():
    with _lock:
        if "ecg" not in _engines:
            from ..services.ecg.analyzer import ECGAnalyzer
            _engines["ecg"] = ECGAnalyzer(WEIGHTS)
        return _engines["ecg"]


def get_xray():
    with _lock:
        if "xray" not in _engines:
            from ..services.xray.analyzer import XrayAnalyzer
            _engines["xray"] = XrayAnalyzer(gate_path=WEIGHTS / "xray_gate" / "gate.joblib")
        return _engines["xray"]


def study_dir(study_id: int) -> Path:
    d = STORAGE / f"study_{study_id:06d}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_result(study_id: int, result: dict) -> None:
    (study_dir(study_id) / "result.json").write_text(json.dumps(result))


def load_result(study_id: int) -> dict | None:
    f = study_dir(study_id) / "result.json"
    return json.loads(f.read_text()) if f.exists() else None


# ------------------------------------------------------------------ CT worker
_ct_queue: "queue.Queue[tuple[int, str]]" = queue.Queue()
_worker_started = False


def submit_ct(study_id: int, input_name: str) -> None:
    global _worker_started
    with _lock:
        if not _worker_started:
            threading.Thread(target=_ct_worker, daemon=True, name="ct-worker").start()
            _worker_started = True
    _ct_queue.put((study_id, input_name))


def ct_queue_position(study_id: int) -> int:
    return [s for s, _ in list(_ct_queue.queue)].index(study_id) + 1 if any(
        s == study_id for s, _ in list(_ct_queue.queue)) else 0


def _ct_worker():
    from ..services.ct.analyzer import analyze_ct
    from ..services.summaries import summarize_ct
    while True:
        study_id, input_name = _ct_queue.get()
        s = SessionLocal()
        try:
            st = s.get(Study, study_id)
            if st is None:
                continue
            st.status = "running"
            s.commit()
            d = study_dir(study_id)
            data = (d / input_name).read_bytes()
            result = analyze_ct(data, input_name, d, fast=CT_FAST)
            save_result(study_id, result)
            st.summary, st.flagged = summarize_ct(result)
            st.status, st.finished_at = "done", now()
            s.commit()
            audit(s, "analysis_done", "CT", st.patient_id, study_id)
        except Exception as e:  # keep the worker alive
            st = s.get(Study, study_id)
            if st is not None:
                st.status, st.error, st.finished_at = "failed", f"{type(e).__name__}: {e}", now()
                s.commit()
            traceback.print_exc()
        finally:
            s.close()
            _ct_queue.task_done()


def resume_ct_jobs() -> int:
    """After a restart, put CT studies that were queued or running back in the queue."""
    s = SessionLocal()
    try:
        pending = s.query(Study).filter(Study.modality == "CT", Study.status.in_(("queued", "running"))).all()
        for st in pending:
            if (study_dir(st.id) / st.input_name).exists():
                st.status = "queued"
                submit_ct(st.id, st.input_name)
            else:
                st.status, st.error = "failed", "Input file missing after restart."
        s.commit()
        return len(pending)
    finally:
        s.close()
