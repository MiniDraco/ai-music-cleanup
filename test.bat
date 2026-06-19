@echo off
REM ============================================================
REM  CLI smoke test on the copied ACE-Step MP3.
REM  Defaults to the "neutral" preset (no reference WAV needed).
REM  Pass any extra args through to cli.py, e.g.:
REM     test.bat --preset pop --use-stems
REM ============================================================
setlocal
cd /d "%~dp0"
title AI Music Cleanup - Test

if not exist ".venv\Scripts\activate.bat" (
    echo [FAIL] .venv not found. Run install.bat first.
    exit /b 1
)

set "TEST_FILE=test_inputs\ACE_Step1.5_xl_turbo_00006_.mp3"
if not exist "%TEST_FILE%" (
    echo [FAIL] %TEST_FILE% not found.
    echo        Drop a Suno / ACE-Step file there, or re-run install.bat
    echo        to copy from the parent Projects folder.
    exit /b 1
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo [FAIL] could not activate .venv
    exit /b 1
)

if not exist "test_inputs\out" mkdir "test_inputs\out"

echo.
echo ============================================================
echo  Running cleanup on:
echo    %TEST_FILE%
echo  Output:
echo    test_inputs\out\ACE_Step1.5_xl_turbo_00006_.cleaned.wav
echo  Extra args: %*
echo ============================================================
echo.

python cli.py "%TEST_FILE%" -o "test_inputs\out\ACE_Step1.5_xl_turbo_00006_.cleaned.wav" %*
set "RC=%errorlevel%"

if not "%RC%"=="0" (
    echo.
    echo ============================================================
    echo  TEST FAILED ^(exit code %RC%^). See traceback above.
    echo ============================================================
    exit /b %RC%
)

echo.
echo ============================================================
echo  TEST OK. Cleaned file:
echo    %CD%\test_inputs\out\ACE_Step1.5_xl_turbo_00006_.cleaned.wav
echo ============================================================
exit /b 0
