@echo off
setlocal
rem ===========================================================================
rem  Pickleball AI - DEIMv2_BYTETRACK
rem  Detection model: DEIMv2 bounding-box detector (official Intellindust DEIMv2 engine + ATTO COCO weights, NON-COMMERCIAL licence, generic COCO 'sports ball' class) - needs the extra packages in requirements-extras.txt
rem  Tracking method: ByteTrack (ball-tuned)
rem  Base profile   : config\combos\DEIMv2_BYTETRACK.yaml (inherits config\settings.yaml)
rem  Full pipeline: check env -> verify deps -> detect cameras -> load model
rem  -> track -> 3D trajectory -> live dashboard -> save results separately.
rem  Extra arguments are passed to main.py (e.g. --no-display --max-frames 300).
rem ===========================================================================
cd /d "%~dp0.."
title Pickleball AI - DEIMv2_BYTETRACK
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
python -c "import torchvision, safetensors, huggingface_hub, faster_coco_eval" >nul 2>nul
if errorlevel 1 (
  echo [SETUP] DEIMv2 needs extra packages. Installing from requirements-extras.txt ...
  python -m pip install -r requirements-extras.txt
  if errorlevel 1 (
    echo [ERROR] Could not install the DEIMv2 dependencies ^(torchvision, safetensors,
    echo         huggingface_hub, faster-coco-eval^). They are open-source packages; install
    echo         them manually and run this launcher again.
    pause
    exit /b 1
  )
)
python main.py --config config\combos\DEIMv2_BYTETRACK.yaml %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo [DONE] DEIMv2_BYTETRACK finished. Results saved under results\) else (echo [EXIT] DEIMv2_BYTETRACK stopped with code %RC%.)
pause
exit /b %RC%
