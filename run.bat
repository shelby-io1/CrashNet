@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating project virtual environment...
    py -3 -m venv .venv
    if errorlevel 1 goto :error
)

echo Installing missing project dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :error

rem Use a clean local copy of the web stack to avoid stale package folders in .venv.
set "PYTHONPATH=%~dp0.runtime-deps;%PYTHONPATH%"
echo Starting CrashNet at http://127.0.0.1:8000
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
goto :end

:error
echo.
echo CrashNet could not start. Check the error above.
pause
exit /b 1

:end
endlocal
