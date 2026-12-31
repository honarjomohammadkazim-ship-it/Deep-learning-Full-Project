#!/usr/bin/env bash
# One-time setup on Linux / macOS. Needs Python 3.10-3.13 and Node.js 20+.
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_models.py
[ -f frontend/dist/index.html ] || (cd frontend && npm install && npm run build)
echo "Setup finished. Run ./start.sh"
