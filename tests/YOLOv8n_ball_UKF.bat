@echo off
setlocal
rem  Pickleball AI - automated test configuration: YOLOv8n_ball_UKF
rem  Detection model: YOLOv8n-ball (models\ball_detection\best.zip)
rem  Tracking method: Physics UKF (unscented Kalman tracker, 4-state image motion + chi-square gating)
cd /d "%~dp0.."
title Pickleball AI - YOLOv8n_ball_UKF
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
python main.py --config config\combos\YOLOv8n_ball_UKF.yaml %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo [DONE] YOLOv8n_ball_UKF finished. Results saved under results\) else (echo [EXIT] YOLOv8n_ball_UKF stopped with code %RC%.)
pause
exit /b %RC%
