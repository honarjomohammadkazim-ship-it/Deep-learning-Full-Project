"""Anatomy Mirror API inside the combined app (/api/mirror/...)."""
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.mirror import config, router, samples
from app.mirror import landmarks as lm


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Mirror router with its data and model files redirected to a temporary folder."""
    monkeypatch.setattr(config, "LANDMARK_CSV", tmp_path / "pose_landmarks.csv")
    monkeypatch.setattr(config, "USER_CSV", tmp_path / "user_samples.csv")
    monkeypatch.setattr(config, "CLASSIFIER_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(samples, "USER_POSES_JSON", tmp_path / "user_poses.json")
    monkeypatch.setattr(router, "service", router.ModelService())
    app = FastAPI()
    app.include_router(router.router)
    with TestClient(app) as c:
        yield c


def post_samples(client, label, points):
    body = {"label": label, "world": points.tolist(), "visibility": np.ones((len(points), lm.COUNT)).tolist()}
    return client.post("/api/mirror/samples", json=body)


def test_untrained_model(client):
    model = client.get("/api/mirror/model").json()
    assert not model["trained"] and len(model["muscle_groups"]) >= 10


def test_teach_train_classify_and_coach(client, toy_data):
    points, labels = toy_data
    for label in ("standing", "arms_up"):
        reply = post_samples(client, label, points[labels == label])
        assert reply.status_code == 200 and reply.json()["stored"] == 40
    trained = client.post("/api/mirror/train", json={"algorithm": "logreg"})
    assert trained.status_code == 200
    assert [c["label"] for c in trained.json()["classes"]] == ["arms_up", "standing"]

    pose = points[labels == "arms_up"][0]
    one = client.post("/api/mirror/classify", json={"world": pose.tolist(), "visibility": [1.0] * lm.COUNT}).json()
    assert one["label"] == "arms_up" and "left_knee" in one["angles"]

    with client.websocket_connect("/api/mirror/ws") as socket:
        for i in range(5):
            socket.send_json({"t": i * 100, "world": pose.tolist(), "visibility": [1.0] * lm.COUNT})
            reply = socket.receive_json()
        assert reply["label"] == "arms_up"
        socket.send_json({"type": "summary"})
        assert socket.receive_json()["poses"][0]["label"] == "arms_up"
        socket.send_json({"t": 600, "world": [[0, 0, 0]], "visibility": [1.0]})
        assert socket.receive_json()["type"] == "error"


def test_training_needs_enough_samples(client, toy_data):
    points, labels = toy_data
    post_samples(client, "standing", points[labels == "standing"])
    post_samples(client, "arms_up", points[labels == "arms_up"][:5])
    reply = client.post("/api/mirror/train", json={"algorithm": "logreg"})
    assert reply.status_code == 422 and "too few samples" in reply.json()["detail"]


def test_bad_requests_are_rejected(client, toy_data):
    points, _ = toy_data
    assert post_samples(client, "???", points[:3]).status_code == 422
    assert client.post("/api/mirror/samples", json={"label": "x", "world": [[[0, 0, 0]]], "visibility": [[1]]}).status_code == 422
    assert client.post("/api/mirror/train", json={"algorithm": "magic"}).status_code == 422
    assert client.post("/api/mirror/classify", json={"world": [[0, 0, 0]], "visibility": [1]}).status_code == 422


def test_delete_samples(client, toy_data):
    points, labels = toy_data
    post_samples(client, "standing", points[labels == "standing"])
    assert client.delete("/api/mirror/samples/standing").json() == {"removed": 40, "counts": {}}


def test_vitals_endpoint_says_why_when_too_short(client):
    t = list(np.arange(0, 3, 1 / 30))
    reply = client.post("/api/mirror/vitals", json={"t": t, "rgb": [[150, 100, 90]] * len(t)}).json()
    assert reply["pulse"]["bpm"] is None and reply["pulse"]["reason"]
    assert reply["breathing"]["rpm"] is None


def test_session_report_is_a_pdf(client):
    body = {"poses": [{"title": "Squat", "seconds": 12.5, "times_entered": 4, "longest_hold": 3.1, "mean_score": 82}],
            "posture": {"shoulder_tilt": {"value": 1.2, "ok": True}, "head_forward": {"value": None, "reason": "Turn sideways"}},
            "vitals": [{"t": 0, "bpm": 72, "rpm": 14}, {"t": 2, "bpm": 74, "rpm": 15}, {"t": 4, "bpm": None, "rpm": 15}],
            "jitter": {"raw": 6.1, "out": 1.4}, "filter": "One Euro then Kalman", "squats": 4}
    reply = client.post("/api/mirror/report", json=body)
    assert reply.status_code == 200 and reply.content[:4] == b"%PDF"
