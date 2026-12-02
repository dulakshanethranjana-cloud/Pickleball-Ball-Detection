@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3.9+ and add it to PATH.
    pause
    exit /b 1
)

python run_live.py %*
if errorlevel 1 pause
endlocal
