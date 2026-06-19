@echo off
REM ============================================================
REM  Launch the Gradio UI. Fails loudly if venv isn't ready.
REM ============================================================
setlocal
cd /d "%~dp0"
title AI Music Cleanup - UI

if not exist ".venv\Scripts\activate.bat" (
    echo [FAIL] .venv not found. Run install.bat first.
    exit /b 1
)
if not exist "app.py" (
    echo [FAIL] app.py not found in %CD%
    exit /b 1
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo [FAIL] could not activate .venv
    exit /b 1
)

python app.py
exit /b %errorlevel%
