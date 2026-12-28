@echo off
setlocal
rem Runs every model x tracker combination on the bundled fixtures (synthetic stereo pair + recorded clip).
rem No physical cameras are used. Reports: results\test_results\comparison\comparison.md
cd /d "%~dp0.."
title Pickleball AI - automated test matrix
set "PYTHONIOENCODING=utf-8"
set "YOLO_VERBOSE=False"
if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"
python tools\run_test_matrix.py --suite all %*
echo.
pause
exit /b %ERRORLEVEL%
