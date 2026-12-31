@echo off
REM One-time setup on Windows.
REM Needs 64-bit Python 3.10, 3.11, 3.12 or 3.13 (3.12 recommended).
REM Node.js is only needed if frontend\dist is missing.
cd /d %~dp0

REM Pick a suitable Python: the "py" launcher first (it can choose a version), then "python".
set PY=
for %%V in (3.12 3.11 3.13 3.10) do (
  if not defined PY (
    py -%%V-64 -c "import sys" >nul 2>&1 && set PY=py -%%V-64
  )
)
if not defined PY set PY=python
%PY% scripts\check_python.py || goto :err

REM Recreate the environment if an older attempt used another Python.
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe scripts\check_python.py >nul 2>&1 || rmdir /s /q .venv
)
if not exist .venv\Scripts\python.exe (
  %PY% -m venv .venv || goto :err
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
REM If pypi.org is slow or blocked, try the Tsinghua mirror.
pip install -r requirements.txt || pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple || goto :err
python scripts\download_models.py || goto :err
if exist frontend\dist\index.html (
  echo Frontend already built - Node.js not needed.
) else (
  cd frontend
  call npm install || goto :err
  call npm run build || goto :err
  cd ..
)
echo.
echo Setup finished. Run start.bat to open the app.
pause
exit /b 0
:err
echo.
echo Setup failed. Read the message above.
pause
exit /b 1
