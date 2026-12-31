#!/usr/bin/env bash
# Starts the app at http://localhost:8000
cd "$(dirname "$0")"
. .venv/bin/activate
cd backend && exec python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
