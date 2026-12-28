@echo off
setlocal
rem ===========================================================================
rem  Pickleball AI - WASB_SBDT_BYTETRACK
rem  Detection model: WASB-SBDT HRNet heatmap ball localisation (3-frame stack, official NTTCOM WASB-SBDT implementation, badminton sport weights - none of the five models are pickleball-trained)
rem  Tracking method: ByteTrack (ball-tuned)
rem  Base profile   : config\combos\WASB_SBDT_BYTETRACK.yaml (inherits config\settings.yaml)
rem  Full pipeline: check env -> verify deps -> detect cameras -> load model
rem  -> track -> 3D trajectory -> live dashboard -> save results separately.
rem  Extra arguments are passed to main.py (e.g. --no-display --max-frames 300).
rem ===========================================================================
cd /d "%~dp0.."
title Pickleball AI - WASB_SBDT_BYTETRACK
set "PYTHONIOENCODING=utf-8"
set "YOLO_VERBOSE=False"
if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python was not found on PATH. Install Python 3.10 or newer ^(64-bit^) first.
  pause
  exit /b 1
)
python -c "import numpy, cv2, yaml, scipy, torch, ultralytics, psutil" >nul 2>nul
if errorlevel 1 (
  echo [SETUP] Required Python packages are missing. Installing from requirements.txt ...
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [ERROR] Dependency installation failed. Run manually: python -m pip install -r requirements.txt
    pause
    exit /b 1
  )
)
python main.py --config config\combos\WASB_SBDT_BYTETRACK.yaml %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo [DONE] WASB_SBDT_BYTETRACK finished. Results saved under results\) else (echo [EXIT] WASB_SBDT_BYTETRACK stopped with code %RC%.)
pause
exit /b %RC%
