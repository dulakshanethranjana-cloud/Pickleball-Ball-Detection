@echo off
setlocal
rem ===========================================================================
rem  Pickleball AI - camera connection checker (one-click).
rem  Scans external GoPro / phone cameras, prints the selected scenario and
rem  roles, then opens BOTH feeds and verifies a first frame from each.
rem  Laptop built-in webcams are NEVER used or selected.
rem  Optional extra args are passed to main.py, e.g.:
rem    check_cameras.bat --phone-url http://192.168.1.50:8080/video
rem ===========================================================================
cd /d "%~dp0"
title Pickleball AI - Camera Check
set "PYTHONIOENCODING=utf-8"
if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python was not found on PATH. Install Python 3.10 or newer ^(64-bit^) and run again.
  pause
  exit /b 1
)
python tools\install_dependencies.py
if errorlevel 1 (
  echo [ERROR] Dependency setup failed. Run manually: python -m pip install -r requirements.txt
  pause
  exit /b 1
)
echo.
python main.py --check-cameras %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
  echo [DONE] Camera check passed - both external camera feeds are ready.
) else (
  echo [CAMERA CHECK FAILED] See the message above.
  echo   Phone app downloads/QR codes: phone_setup\PHONE_CAMERA_SETUP.md
  echo   Camera/troubleshooting guide: docs\CAMERA_SETUP.md
)
pause
exit /b %RC%
