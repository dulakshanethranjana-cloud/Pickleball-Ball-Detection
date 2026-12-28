@echo off
setlocal
rem  Pickleball AI - automated test configuration: YOLOv8n_ball_MONOTRACK
rem  Detection model: YOLOv8n-ball (models\ball_detection\best.zip)
rem  Tracking method: MonoTrack adapter - reports UNAVAILABLE (no pretrained weights published).
cd /d "%~dp0.."
title Pickleball AI - YOLOv8n_ball_MONOTRACK
set "PYTHONIOENCODING=utf-8"
set "YOLO_VERBOSE=False"
if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python was not found on PATH. Install Python 3.10 or newer ^(64-bit^) first.
  pause
  exit /b 1
)
python main.py --config config\combos\YOLOv8n_ball_MONOTRACK.yaml %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo [DONE] YOLOv8n_ball_MONOTRACK finished.) else (echo [EXIT] YOLOv8n_ball_MONOTRACK stopped with code %RC%.)
pause
exit /b %RC%
