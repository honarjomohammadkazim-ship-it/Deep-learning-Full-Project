"""Settings, read from environment variables with safe defaults."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # project folder
DATA_DIR = Path(os.environ.get("LIFEXRAY_DATA", ROOT / "data"))
STORAGE = DATA_DIR / "storage"
WEIGHTS = Path(os.environ.get("LIFEXRAY_WEIGHTS", ROOT / "weights"))
SAMPLES = ROOT / "samples"
FRONTEND_DIST = ROOT / "frontend" / "dist"
DB_URL = os.environ.get("LIFEXRAY_DB", f"sqlite:///{DATA_DIR / 'lifexray.db'}")
API_TOKEN = os.environ.get("LIFEXRAY_TOKEN", "")      # empty = no token needed (local use)
CT_FAST = os.environ.get("LIFEXRAY_CT_FAST", "1") != "0"
MAX_UPLOAD_MB = int(os.environ.get("LIFEXRAY_MAX_UPLOAD_MB", "600"))
ENABLE = {m: os.environ.get(f"LIFEXRAY_ENABLE_{m.upper()}", "1") != "0" for m in ("ecg", "xray", "ct", "vitals")}

for d in (DATA_DIR, STORAGE):
    d.mkdir(parents=True, exist_ok=True)
