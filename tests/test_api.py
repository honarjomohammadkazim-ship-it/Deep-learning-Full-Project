import io

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_and_system():
    with client:
        assert client.get("/api/health").json() == {"status": "ok"}
        assert "intended_use" in client.get("/api/system").json()


def test_patient_crud_and_duplicate():
    with client:
        r = client.post("/api/patients", json={"mrn": "T-API-1", "sex": "F", "birth_year": 1980})
        assert r.status_code == 201
        pid = r.json()["id"]
        assert client.post("/api/patients", json={"mrn": "T-API-1"}).status_code == 409
        assert client.patch(f"/api/patients/{pid}", json={"mrn": "T-API-1", "display_name": "x"}).json()["display_name"] == "x"
        assert any(p["id"] == pid for p in client.get("/api/patients?q=t-api").json())
        assert client.delete(f"/api/patients/{pid}").status_code == 204
        assert client.get(f"/api/patients/{pid}").status_code == 404


def test_bad_uploads_are_refused_cleanly():
    with client:
        r = client.post("/api/ct/analyze", files={"file": ("scan.txt", b"hello", "text/plain")})
        assert r.status_code == 400
        r = client.post("/api/xray/analyze", files={"file": ("x.png", b"", "image/png")})
        assert r.status_code == 400
        r = client.post("/api/vitals/analyze", json={"times_s": [0, 1], "rgb": [[1, 2, 3]]})
        assert r.status_code == 422


def test_unknown_study_and_sample():
    with client:
        assert client.get("/api/studies/999999").status_code == 404
        assert client.get("/api/samples/unknown").status_code == 404
        assert client.post("/api/ecg/samples/does-not-exist").status_code in (404, 503)


def test_vitals_end_to_end_creates_a_study():
    import numpy as np
    from tests.test_rppg import fake_face
    t, rgb = fake_face(80)
    with client:
        r = client.post("/api/vitals/analyze", json={"times_s": t.tolist(), "rgb": rgb.tolist(), "method": "pos"})
        assert r.status_code == 200, r.text
        s = r.json()
        assert abs(s["result"]["heart_rate_bpm"] - 80) < 3
        assert s["summary"]["heart_rate_bpm"] == s["result"]["heart_rate_bpm"]
        pdf = client.get(f"/api/studies/{s['id']}/report.pdf")
        assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
