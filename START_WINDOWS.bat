@echo off
setlocal
cd /d "%~dp0"
title Sentinel Toxic Comment Classifier
where py >nul 2>&1
if errorlevel 1 goto pythonfallback
for %%V in (3.13 3.12 3.11) do (
    py -%%V -c "import sys; assert sys.maxsize.bit_length() == 63" >nul 2>&1
    if not errorlevel 1 (
        py -%%V run.py
        goto finished
    )
)
:pythonfallback
where python >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Install 64-bit Python 3.13 from https://www.python.org/downloads/ and enable Add Python to PATH.
    goto finished
)
python run.py
:finished
echo.
pause
