@echo off
setlocal
rem ===========================================================================
rem  Pickleball AI - YOLO26n_BYTETRACK
rem  Detection model: YOLO26n bounding-box detector (Ultralytics YOLO26n, pickleball fine-tuned checkpoint models\ball_detection\YOLO26n\checkpoints\best.pt; the class name stored in the checkpoint is 'item', so every class is accepted)
rem  Tracking method: ByteTrack (ball-tuned)
rem  Base profile   : config\combos\YOLO26n_BYTETRACK.yaml (inherits config\settings.yaml)
rem  Full pipeline: check env -> verify deps -> detect cameras -> load model
rem  -> track -> 3D trajectory -> live dashboard -> save results separately.
rem  Extra arguments are passed to main.py (e.g. --no-display --max-frames 300).
rem ===========================================================================
cd /d "%~dp0.."
title Pickleball AI - YOLO26n_BYTETRACK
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
python main.py --config config\combos\YOLO26n_BYTETRACK.yaml %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo [DONE] YOLO26n_BYTETRACK finished. Results saved under results\) else (echo [EXIT] YOLO26n_BYTETRACK stopped with code %RC%.)
pause
exit /b %RC%
