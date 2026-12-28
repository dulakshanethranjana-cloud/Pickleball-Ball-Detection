@echo off
setlocal
rem  Pickleball AI - automated test configuration: YOLO11n_ball_OCSORT_UKFMOTION
rem  Detection model: YOLO11n-ball (models\ball_detection\pickleball_ball_best.pt)
rem  Tracking method: OC-SORT (ball-tuned) + UKF motion filter (motion-estimation component)
cd /d "%~dp0.."
title Pickleball AI - YOLO11n_ball_OCSORT_UKFMOTION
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
python main.py --config config\combos\YOLO11n_ball_OCSORT_UKFMOTION.yaml %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo [DONE] YOLO11n_ball_OCSORT_UKFMOTION finished. Results saved under results\) else (echo [EXIT] YOLO11n_ball_OCSORT_UKFMOTION stopped with code %RC%.)
pause
exit /b %RC%
