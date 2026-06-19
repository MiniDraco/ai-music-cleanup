@echo off
REM ============================================================
REM  AI Music Cleanup — installer
REM  Zero-assumption setup: checks every prereq, fails LOUDLY,
REM  never silently continues past a broken step.
REM ============================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"
title AI Music Cleanup - Installer

echo.
echo ============================================================
echo  AI Music Cleanup Installer
echo  Working dir: %CD%
echo ============================================================
echo.

REM --- Sanity: are we in the project folder? -----------------------
if not exist "requirements.txt" (
    echo [FAIL] requirements.txt not found. Run install.bat from the
    echo        ai-music-cleanup folder, not somewhere else.
    goto :error
)
if not exist "pipeline.py" (
    echo [FAIL] pipeline.py not found. Project files appear missing.
    goto :error
)

REM --- 1. Locate a usable Python (3.10 / 3.11 / 3.12) --------------
REM     Strategy: try default `python` first, then the `py` launcher
REM     for each supported minor version. The chosen interpreter is
REM     only used to create the .venv; after that, venv's python wins.
set "PYTHON_EXE="

where python >nul 2>&1
if not errorlevel 1 (
    python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info < (3,13) else 1)" >nul 2>&1
    if not errorlevel 1 set "PYTHON_EXE=python"
)

if not defined PYTHON_EXE (
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3.12 -c "import sys" >nul 2>&1
        if not errorlevel 1 set "PYTHON_EXE=py -3.12"
    )
)
if not defined PYTHON_EXE (
    py -3.11 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PYTHON_EXE=py -3.11"
)
if not defined PYTHON_EXE (
    py -3.10 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PYTHON_EXE=py -3.10"
)

REM --- 1b. Auto-install Python 3.11 if nothing usable found -------
if not defined PYTHON_EXE (
    echo [..]   No Python 3.10-3.12 found. Attempting silent install of
    echo        Python 3.11 via winget ^(user-scope, no UAC^) ...

    where winget >nul 2>&1
    if errorlevel 1 (
        echo [FAIL] winget not on PATH. Cannot auto-install.
        echo.
        echo Manual fix: download and install Python 3.11 from
        echo   https://www.python.org/downloads/release/python-3119/
        echo Tick "Add python.exe to PATH" AND "py launcher" in the installer.
        echo Then re-run install.bat.
        goto :error
    )

    winget install --id Python.Python.3.11 ^
        --silent ^
        --accept-package-agreements ^
        --accept-source-agreements ^
        --scope user
    if errorlevel 1 (
        echo [WARN] user-scope winget install failed, retrying without --scope ...
        winget install --id Python.Python.3.11 ^
            --silent ^
            --accept-package-agreements ^
            --accept-source-agreements
        if errorlevel 1 (
            echo [FAIL] winget install Python 3.11 failed. Check messages above.
            echo        Try manually:  winget install Python.Python.3.11
            goto :error
        )
    )
    echo [OK]   Python 3.11 installed via winget.

    REM py.exe reads the registry on each call, so 3.11 is visible immediately.
    py -3.11 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PYTHON_EXE=py -3.11"
)

if not defined PYTHON_EXE (
    echo [FAIL] Python 3.11 installed but py launcher still cannot find it.
    echo        Open a NEW PowerShell window and re-run install.bat -
    echo        sometimes PATH changes need a fresh shell to take effect.
    echo        Pythons currently visible:
    py -0 2^>nul
    goto :error
)

echo [OK]   Python: %PYTHON_EXE%
for /f "delims=" %%V in ('%PYTHON_EXE% --version 2^>^&1') do set "PYVER=%%V"
echo [OK]   !PYVER!

REM --- 2. pip works in that Python --------------------------------
%PYTHON_EXE% -m pip --version >nul 2>&1
if errorlevel 1 (
    echo [FAIL] pip is broken in %PYTHON_EXE%.
    echo        Try:  %PYTHON_EXE% -m ensurepip --upgrade
    goto :error
)
echo [OK]   pip

REM --- 4. ffmpeg (warn only; soundfile 0.12+ usually handles MP3) --
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [WARN] ffmpeg not found on PATH. MP3 decode may still work via
    echo        libsndfile, but if it doesn't, install with:
    echo            winget install Gyan.FFmpeg
) else (
    echo [OK]   ffmpeg
)

REM --- 5. git (warn only; needed only for Apollo git install) -----
where git >nul 2>&1
if errorlevel 1 (
    echo [WARN] git not on PATH. Apollo git-source install will be skipped
    echo        if pip install look2hear fails.
) else (
    echo [OK]   git
)

REM --- 6. Create venv (using the chosen interpreter) --------------
if not exist ".venv\Scripts\python.exe" (
    echo [..]   Creating venv at .venv using %PYTHON_EXE% ...
    %PYTHON_EXE% -m venv .venv
    if errorlevel 1 (
        echo [FAIL] venv creation failed. Is the venv module installed?
        echo        Try:  %PYTHON_EXE% -m ensurepip --upgrade
        goto :error
    )
)
echo [OK]   venv

REM --- 7. Activate venv -------------------------------------------
call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo [FAIL] could not activate .venv\Scripts\activate.bat
    goto :error
)

REM --- 8. Upgrade pip/setuptools/wheel -----------------------------
echo [..]   Upgrading pip / setuptools / wheel ...
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo [FAIL] pip upgrade failed ^(network?^). Re-run install.bat.
    goto :error
)

REM --- 9. PyTorch (CUDA 12.1 wheels; falls back to CPU at runtime) -
echo.
echo [..]   Installing PyTorch ^(CUDA 12.1 wheels, ~2.5 GB^) ...
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 (
    echo [FAIL] PyTorch install failed.
    echo        Common cause: network drop, disk full, or wrong index URL.
    goto :error
)

REM --- 10. Project requirements -----------------------------------
echo.
echo [..]   Installing requirements.txt ...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo [FAIL] requirements install failed. See pip error above.
    goto :error
)

REM --- 11. Apollo (optional; pipeline skips this stage on failure) -
echo.
echo [..]   Trying optional Apollo install ^(look2hear^) ...
python -m pip install look2hear
if errorlevel 1 (
    echo [WARN] pip install look2hear failed.
    where git >nul 2>&1
    if !errorlevel! EQU 0 (
        echo [..]   Trying git source ...
        python -m pip install "git+https://github.com/JusperLee/Apollo.git"
        if errorlevel 1 (
            echo [WARN] Apollo git install also failed. The pipeline's
            echo        Apollo stage will pass through with a warning.
        ) else (
            echo [OK]   Apollo via git source
        )
    ) else (
        echo [WARN] git not available; skipping Apollo git install.
        echo        Pipeline's Apollo stage will pass through.
    )
) else (
    echo [OK]   look2hear
)

REM --- 12. Compile-check our own code -----------------------------
echo.
echo [..]   Compile-checking project code ...
python -m py_compile vram.py presets.py pipeline.py app.py cli.py ^
    stages\__init__.py stages\io_utils.py stages\dsp.py ^
    stages\apollo.py stages\audiosr_stage.py stages\demucs_stage.py ^
    stages\deepfilternet_stage.py stages\matchering_stage.py stages\loudness.py
if errorlevel 1 (
    echo [FAIL] project code has a syntax error.
    goto :error
)
echo [OK]   project code compiles

REM --- 13. Import smoke-test (core must pass; optional may warn) ---
echo.
echo [..]   Verifying core imports ...
python -c "import gradio, soundfile, scipy, numpy, pedalboard, pyloudnorm, matchering; print('[OK]   core imports')"
if errorlevel 1 (
    echo [FAIL] core dependency import failed.
    goto :error
)

echo [..]   Verifying optional imports ...

python -c "import audiosr" >nul 2>&1
if errorlevel 1 (
    echo [WARN] audiosr import failed - bandwidth-extension stage will pass through
) else (
    echo [OK]   audiosr
)

python -c "import demucs.api" >nul 2>&1
if errorlevel 1 (
    echo [WARN] demucs import failed - stem separation will pass through
) else (
    echo [OK]   demucs
)

python -c "from df.enhance import init_df" >nul 2>&1
if errorlevel 1 (
    echo [WARN] deepfilternet import failed - vocal denoise will pass through
) else (
    echo [OK]   deepfilternet
)

python -c "import look2hear" >nul 2>&1
if errorlevel 1 (
    echo [WARN] look2hear import failed - Apollo stage will pass through
) else (
    echo [OK]   look2hear ^(Apollo^)
)

REM --- 14. CUDA visibility report (informational) -----------------
echo.
echo [..]   GPU report:
python -c "import torch; print('  CUDA available:', torch.cuda.is_available()); print('  Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
if errorlevel 1 (
    echo [WARN] could not query torch. Continuing.
)

REM --- 15. Copy test MP3 from the Projects folder -----------------
echo.
if not exist "test_inputs" mkdir "test_inputs"
set "SRC=..\ACE_Step1.5_xl_turbo_00006_.mp3"
if exist "%SRC%" (
    copy /Y "%SRC%" "test_inputs\ACE_Step1.5_xl_turbo_00006_.mp3" >nul
    if errorlevel 1 (
        echo [WARN] copy of test MP3 failed.
    ) else (
        echo [OK]   copied test MP3 to test_inputs\
    )
) else (
    echo [WARN] %SRC% not found. Drop a Suno/ACE-Step file in
    echo        test_inputs\ manually to use test.bat.
)

echo.
echo ============================================================
echo  INSTALL COMPLETE
echo ------------------------------------------------------------
echo  test.bat     CLI smoke run on test_inputs\ACE_Step1.5_*.mp3
echo  run.bat      launch Gradio UI at http://localhost:7860
echo ============================================================
exit /b 0

:error
echo.
echo ============================================================
echo  INSTALL FAILED. See messages above. Nothing else has run.
echo ============================================================
exit /b 1
