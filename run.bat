@echo off
setlocal
rem ===========================================================================
rem  Pickleball AI - one-click launcher for the dual-camera 3D ball system.
rem  Steps: check Python -> verify dependencies -> verify model weights ->
rem         detect cameras -> load model -> track -> reconstruct 3D -> dashboard
rem         -> save results.  Extra arguments are passed to main.py, e.g.:
rem         run.bat --config config\combos\TrackNetV3_OCSORT.yaml --no-display
rem         run.bat --config config\combos\YOLO26n_BYTETRACK.yaml
rem  Models: the five required detectors (TrackNetV3, TrackNetV4, YOLO26n,
rem          WASB-SBDT, DEIMv2) plus the two original baselines (YOLOv8n-ball,
rem          YOLO11n-ball). Default = YOLO26n + OC-SORT, the best verified
rem          combination on the bundled recorded clip (docs\PERFORMANCE_REPORT.md
rem          section 7). Caveats printed at init: TrackNetV4's only checkpoint is
rem          this project's own 1-epoch SMOKE ARTIFACT (runs, detects nothing) and
rem          DEIMv2's weights are generic MS COCO (its ball head peaks at 0.09 on
rem          1280x720 footage). Neither is presented as a working detector.
rem ===========================================================================
cd /d "%~dp0"
title Pickleball AI - Dual-Camera 3D Ball Tracking
set "PYTHONIOENCODING=utf-8"
set "YOLO_VERBOSE=False"
if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python was not found on PATH. Install Python 3.10 or newer ^(64-bit^) and run run.bat again.
  pause
  exit /b 1
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
  echo [ERROR] Python 3.10 or newer is required. Found:
  python --version
  pause
  exit /b 1
)
echo [1/4] Python environment OK
python --version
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
echo [2/4] Dependencies OK
python main.py --verify-weights
if errorlevel 1 (
  echo [ERROR] Trained model weights are missing or modified. Restore the original files listed in models\ball_detection\WEIGHTS_MANIFEST.json
  pause
  exit /b 1
)
echo [3/4] Detection weights verified
python main.py --config config\settings.yaml %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
  echo [DONE] Pickleball AI finished. Results are in the results\ folder.
) else if "%RC%"=="2" (
  echo [CONFIG] Configuration problem - or the selected detection model has no weights available.
  echo           See the message above, "python main.py --list-combos" and RESOURCE_INVENTORY.md.
) else if "%RC%"=="4" (
  echo [CAMERAS] Two working cameras were not found. Connect both cameras ^(GoPro: USB Webcam mode^),
  echo           run "python main.py --list-cameras" for details, or choose another camera.mode in config\settings.yaml.
) else if "%RC%"=="5" (
  echo [TRACKER] The selected tracking method is not available in this build ^(see message above^).
) else (
  echo [EXIT] Pickleball AI stopped with code %RC%.
)
pause
exit /b %RC%
