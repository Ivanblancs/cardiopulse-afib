@echo off
echo ====================================================
echo   CardioPulse AFIB - Thesis ECG Diagnostic WebApp
echo ====================================================
echo.
set "VENV_PY=C:\Users\Christian Ivan\AFIB_UI\ecg_backend\venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
  echo [WARN] Existing thesis venv not found at %VENV_PY%
  echo        Falling back to system python...
  set "VENV_PY=python"
)

echo Starting Flask + PyTorch Backend on http://127.0.0.1:5000 ...
start "" http://127.0.0.1:5000
"%VENV_PY%" "D:\AFIB-Thesis-WebApp\backend\app.py"
pause
