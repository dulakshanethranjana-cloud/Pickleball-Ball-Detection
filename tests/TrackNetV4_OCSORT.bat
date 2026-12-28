@echo off
setlocal
rem ===========================================================================
rem  Pickleball AI - TrackNetV4_OCSORT
rem  Detection model: TrackNetV4 heatmap ball localisation (3-frame TypeA stack, official PyTorch port)
rem                   WARNING - the official repository publishes NO weights. The checkpoint shipped here is
rem                   this project's own 1-epoch/8-sample CPU SMOKE ARTIFACT: it loads strictly and runs, but
rem                   its output is measured to be input-independent, so this launcher detects nothing.
rem                   Every report labels it as a smoke test, never as a trained detector.
rem  Tracking method: OC-SORT (ball-tuned)
rem  Base profile   : config\combos\TrackNetV4_OCSORT.yaml (inherits config\settings.yaml)
rem  Full pipeline: check env -> verify deps -> detect cameras -> load model
rem  -> track -> 3D trajectory -> live dashboard -> save results separately.
rem  Extra arguments are passed to main.py (e.g. --no-display --max-frames 300).
rem ===========================================================================
cd /d "%~dp0.."
title Pickleball AI - TrackNetV4_OCSORT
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
python main.py --config config\combos\TrackNetV4_OCSORT.yaml %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo [DONE] TrackNetV4_OCSORT finished. Results saved under results\) else (echo [EXIT] TrackNetV4_OCSORT stopped with code %RC%.)
pause
exit /b %RC%
