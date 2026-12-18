@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=.venv\Scripts\python.exe"
set "URL=http://127.0.0.1:8000/"

rem Reuse an already-running local CrashNet server instead of starting a duplicate.
powershell -NoProfile -Command "try { $r=Invoke-WebRequest -Uri '%URL%' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1" >nul 2>&1
if not errorlevel 1 (
    echo CrashNet is already running. Opening %URL%
    start "" "%URL%"
    goto :end
)

if not exist "%PYTHON%" (
    echo Creating project virtual environment...
    py -3.13 -m venv .venv 2>nul
    if errorlevel 1 py -3 -m venv .venv
    if errorlevel 1 goto :error
)

rem Use the prepared local dependencies when present; fresh installs use the venv.
if exist ".runtime-deps\" set "PYTHONPATH=%~dp0.runtime-deps;%PYTHONPATH%"

"%PYTHON%" -c "import fastapi, uvicorn, torch, numpy, pandas, sklearn, joblib, matplotlib, jinja2" >nul 2>&1
if errorlevel 1 (
    echo Installing project dependencies. This is only needed on first run...
    "%PYTHON%" -m pip install --retries 3 --timeout 60 -r requirements.txt
    if errorlevel 1 goto :error
)

echo Starting CrashNet at %URL%
echo Your browser will open now. Keep this window open while using CrashNet.
start "" "%URL%"
"%PYTHON%" -m uvicorn app:app --host 127.0.0.1 --port 8000
if errorlevel 1 goto :error
goto :end

:error
echo.
echo CrashNet could not start. Check the error above.
pause
exit /b 1

:end
endlocal
