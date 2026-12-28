@echo off
setlocal
rem ===========================================================================
rem  Pickleball AI - TrackNetV3_BYTETRACK
rem  Detection model: TrackNetV3 heatmap ball localisation (8-frame stack + running median background, official qaz812345 TrackNet implementation, pickleball fine-tuned weights models\ball_detection\TrackNetV3\checkpoints\best.pt)
rem  Tracking method: ByteTrack (ball-tuned)
rem  Base profile   : config\combos\TrackNetV3_BYTETRACK.yaml (inherits config\settings.yaml)
rem  Full pipeline: check env -> verify deps -> detect cameras -> load model
rem  -> track -> 3D trajectory -> live dashboard -> save results separately.
rem  Extra arguments are passed to main.py (e.g. --no-display --max-frames 300).
rem ===========================================================================
cd /d "%~dp0.."
title Pickleball AI - TrackNetV3_BYTETRACK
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
python main.py --config config\combos\TrackNetV3_BYTETRACK.yaml %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo [DONE] TrackNetV3_BYTETRACK finished. Results saved under results\) else (echo [EXIT] TrackNetV3_BYTETRACK stopped with code %RC%.)
pause
exit /b %RC%
