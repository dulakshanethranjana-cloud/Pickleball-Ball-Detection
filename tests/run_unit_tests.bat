@echo off
setlocal
rem Runs the unit tests (pure Python / NumPy checks; the detector integration test loads a model).
cd /d "%~dp0.."
title Pickleball AI - unit tests
set "PYTHONIOENCODING=utf-8"
set "YOLO_VERBOSE=False"
if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"
python tests\test_units.py %*
echo.
pause
exit /b %ERRORLEVEL%
