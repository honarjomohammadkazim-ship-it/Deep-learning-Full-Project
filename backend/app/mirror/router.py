"""Anatomy Mirror API (/api/mirror/...).

The camera picture never leaves the browser. The browser sends body landmarks (33 points in
metres) for pose coaching, and the mean skin colour of the face for the camera pulse.
"""
from __future__ import annotations

import json
import pickle
import threading

import numpy as np
import sklearn
from fastapi import APIRouter, HTTPException, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from . import __version__, config, features, muscles, samples, trainer, training
from . import landmarks as lm
from .classifier import ANGLE_NAMES, ModelNotTrained, PoseClassifier
from .coach import Coach

MAX_SAMPLES_PER_REQUEST = 600
APP_VALIDATION_FOLDS = 5


class ModelService:
    """Owns the pose classifier; retrains it if it was saved by another scikit-learn version."""

    def __init__(self):
        self.classifier = None
        self._train_lock = threading.Lock()
        self._loaded = False

    def ensure(self):
        if self._loaded:
            return
        self._loaded = True
        try:
            model = PoseClassifier.load()
            if model.info.get("sklearn") != sklearn.__version__:
                raise ModelNotTrained("saved with a different scikit-learn version")
            self.classifier = model
        except (ModelNotTrained, pickle.UnpicklingError, AttributeError, ImportError, EOFError, ValueError, FileNotFoundError):
            try:
                self.classifier = trainer.train_and_save(validate=False)
            except (FileNotFoundError, ValueError):
                self.classifier = None

    def phase_tracker(self):
        """A new live squat-phase tracker (temporal model), or None when the model file is missing."""
        if not hasattr(self, "_phase"):
            try:
                from .temporal import PhaseTracker
                self._phase = PhaseTracker.load()
            except (ImportError, OSError, RuntimeError, KeyError):
                self._phase = None
        if self._phase is None:
            return None
        from .temporal import PhaseTracker
        return PhaseTracker(self._phase.model, self._phase.info)

    def require(self):
        self.ensure()
        if self.classifier is None:
            raise HTTPException(503, "The pose classifier is not trained yet.")
        return self.classifier

    def train(self, algorithm):
        if not self._train_lock.acquire(blocking=False):
            raise HTTPException(409, "Training is already running")
        try:
            self.classifier = trainer.train_and_save(algorithm, max_folds=APP_VALIDATION_FOLDS)
            return self.classifier
        finally:
            self._train_lock.release()


service = ModelService()
router = APIRouter(prefix="/api/mirror", tags=["anatomy mirror"])


class SampleBatch(BaseModel):
    label: str = Field(min_length=1, max_length=40)
    world: list[list[list[float]]] = Field(max_length=MAX_SAMPLES_PER_REQUEST)
    visibility: list[list[float]] = Field(max_length=MAX_SAMPLES_PER_REQUEST)
    primary: list[str] = []
    secondary: list[str] = []


class TrainRequest(BaseModel):
    algorithm: str = training.DEFAULT_ALGORITHM


class PoseFrame(BaseModel):
    world: list[list[float]]
    visibility: list[float]


class VitalsRequest(BaseModel):
    t: list[float] = Field(max_length=4000)                 # seconds
    rgb: list[list[float]] = Field(max_length=4000)         # mean skin colour per frame
    motion_t: list[float] = Field(default=[], max_length=4000)
    motion: list[float] = Field(default=[], max_length=4000)  # shoulder height per frame (metres), for breathing


def model_payload():
    service.ensure()
    model = service.classifier
    user = samples.user_poses()
    payload = {
        "version": __version__,
        "trained": model is not None,
        "algorithms": {key: name for key, (name, _) in training.ALGORITHMS.items()},
        "muscle_groups": [{"id": g, "title": muscles.GROUP_TITLES[g], "pattern": p} for g, p in muscles.GROUPS.items()],
        "user_samples": samples.counts(),
    }
    if model is not None:
        payload.update({
            "info": model.info,
            "classes": [{"label": c, **muscles.describe(c, user)} for c in model.classes],
            "angle_names": ANGLE_NAMES,
            "angle_reference": model.angle_reference,
        })
    from .temporal import info_text
    payload["phase_model"] = info_text()
    if config.METRICS_PATH.exists():
        try:
            payload["evaluation"] = json.loads(config.METRICS_PATH.read_text(encoding="utf-8")).get("summary")
        except (OSError, json.JSONDecodeError):
            pass
    return payload


def _frame(world, visibility):
    w = np.asarray(world, dtype=np.float64)
    v = np.asarray(visibility, dtype=np.float64)
    if w.shape != (lm.COUNT, 3) or v.shape != (lm.COUNT,) or not np.isfinite(w).all():
        raise ValueError("wrong landmark shape")
    return w, v


@router.get("/model")
def model():
    return model_payload()


@router.post("/classify")
def classify(frame: PoseFrame):
    """Classify one pose found in a photo (the browser finds the landmarks)."""
    try:
        w, v = _frame(frame.world, frame.visibility)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    classifier = service.require()
    result = classifier.predict(w)
    user = samples.user_poses()
    angles = features.joint_angles(w)[0]
    return {
        **result,
        **(muscles.describe(result["label"], user) if result["known"] else {}),
        "muscles": muscles.activation(result["label"], user),
        "angles": {name: round(float(a)) for name, a in zip(ANGLE_NAMES, angles)},
        "visible": float(v[lm.BODY].mean()),
    }


@router.get("/samples")
def list_samples():
    return {"counts": samples.counts(), "poses": samples.user_poses()}


@router.post("/samples")
def add_samples(batch: SampleBatch):
    try:
        label, stored = samples.add(batch.label, batch.world, batch.visibility, batch.primary, batch.secondary)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return {"label": label, "stored": stored, "counts": samples.counts()}


@router.delete("/samples/{label}")
def delete_samples(label: str):
    try:
        removed = samples.remove(label)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return {"removed": removed, "counts": samples.counts()}


@router.post("/train")
def train(request: TrainRequest):
    if request.algorithm not in training.ALGORITHMS:
        raise HTTPException(422, f"Unknown algorithm {request.algorithm!r}")
    try:
        service.train(request.algorithm)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(422, str(exc))
    return model_payload()


@router.post("/vitals")
def vitals(req: VitalsRequest):
    """Pulse (POS / CHROM / GREEN) from face colour, breathing from shoulder motion. Nothing is stored."""
    from .vitals import live_vitals
    try:
        return live_vitals(req.t, req.rgb, req.motion_t, req.motion)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.get("/validation")
def validation():
    """Results of the temporal-model study (ml/mirror/temporal/train_temporal.py) and the pose classifier."""
    f = config.REPORT_DIR / "temporal" / "temporal_metrics.json"
    if not f.exists():
        raise HTTPException(404, "No mirror validation results yet.")
    d = json.loads(f.read_text(encoding="utf-8"))
    d.pop("reps", None)
    d.pop("example", None)
    if config.METRICS_PATH.exists():
        try:
            d["pose_classifier"] = json.loads(config.METRICS_PATH.read_text(encoding="utf-8")).get("summary")
        except (OSError, json.JSONDecodeError):
            pass
    d["figures"] = [{"file": n, "title": t} for n, t in FIGURES if (config.REPORT_DIR / "temporal" / n).exists()]
    return d


FIGURES = [("model_comparison.png", "Squat phase: model comparison (5 folds by person)"),
           ("phase_timeline.png", "Live phase output against the reference, one test video"),
           ("ablations.png", "Ablations (TCN)"),
           ("autoencoder_auc.png", "Movement autoencoder against synthetic form faults")]


@router.get("/figures/{name}")
def figure(name: str):
    allowed = {n for n, _ in FIGURES} | {"confusion_tcn.png", "confusion_transformer.png", "confusion_gru.png"}
    f = config.REPORT_DIR / "temporal" / name
    if name not in allowed or not f.exists():
        raise HTTPException(404, "Figure not found.")
    from fastapi.responses import FileResponse
    return FileResponse(f)


@router.post("/report")
def session_report(body: dict):
    """One-page PDF of a mirror session (sent by the browser; nothing is stored on the server)."""
    from .report import build_session_report
    if len(str(body)) > 2_000_000:
        raise HTTPException(413, "Session too large")
    pdf = build_session_report(body)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="anatomy-mirror-session.pdf"'})


@router.websocket("/ws")
async def coach_socket(socket: WebSocket):
    """Live coaching: the browser sends landmarks for each frame and gets the coach's reply."""
    await socket.accept()
    service.ensure()
    coach = None
    phase = service.phase_tracker()
    try:
        while True:
            message = await socket.receive_json()
            kind = message.get("type")
            if kind == "summary":
                await socket.send_json({"type": "summary", **(coach.summary() if coach else {"frames": 0, "poses": []})})
                continue
            if kind == "reset":
                coach = None
                if phase:
                    phase.reset()
                continue
            if service.classifier is None:
                await socket.send_json({"type": "coach", "status": "no_model"})
                continue
            if coach is None or coach.classifier is not service.classifier:
                coach = Coach(service.classifier, samples.user_poses())
            try:
                w, v = _frame(message["world"], message["visibility"])
                t = float(message["t"]) / 1000.0
                reply = coach.update(w, v, t)
                if phase and reply.get("status") == "ok":
                    reply.update(phase.update(w, t) or {})
            except (KeyError, TypeError, ValueError):
                await socket.send_json({"type": "error", "detail": "bad frame"})
                continue
            await socket.send_json({"type": "coach", **reply})
    except WebSocketDisconnect:
        pass
