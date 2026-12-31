@echo off
REM Starts the app at http://localhost:8000 (backend serves the built frontend).
cd /d %~dp0
call .venv\Scripts\activate.bat
cd backend
start "" http://localhost:8000
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
