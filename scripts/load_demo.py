"""Fill an empty app with example patients and studies from the public sample cases.
Start the app first, then:   python scripts/load_demo.py [http://localhost:8000]
"""
import json
import sys
import time
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/") + "/api"


def call(method, path, body=None):
    req = urllib.request.Request(BASE + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        if e.code == 409:
            return None
        raise


def patient(mrn, name, sex, year):
    call("POST", "/patients", {"mrn": mrn, "display_name": name, "sex": sex, "birth_year": year, "notes": "Demo (public sample data)"})
    return next(p for p in call("GET", "/patients") if p["mrn"] == mrn)["id"]


def main():
    ecg = call("GET", "/samples/ecg"); cxr = call("GET", "/samples/xray"); ct = call("GET", "/samples/ct")
    a = patient("DEMO-0001", "Demo patient A", "M", 1958)
    b = patient("DEMO-0002", "Demo patient B", "F", 1971)
    jobs = [("ecg", ecg[0]["id"], a), ("ecg", ecg[1]["id"], b), ("ecg", ecg[2]["id"], a)]
    jobs += [("xray", s["id"], b if i % 2 else a) for i, s in enumerate(cxr) if s["id"] != "not-xray"]
    jobs += [("ct", ct[0]["id"], a)]
    for kind, sid, pid in jobs:
        t = time.time()
        r = call("POST", f"/{kind}/samples/{sid}?patient_id={pid}")
        print(f"{kind:5s} {sid:14s} -> study {r.get('id')} ({time.time() - t:.0f} s)")
    print("Done. CT studies finish in the background; see the Worklist.")


if __name__ == "__main__":
    main()
