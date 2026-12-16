@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "VENV_DIR=%~dp0.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "VENV_PYW=%VENV_DIR%\Scripts\pythonw.exe"
set "REQ_FILE=%~dp0requirements.txt"
set "PYTHONPATH=%~dp0src"

set "DO_SETUP_ONLY=0"
set "DO_CONSOLE=0"
set "DO_REINSTALL=0"

for %%A in (%*) do (
    if /I "%%~A"=="--setup-only" set "DO_SETUP_ONLY=1"
    if /I "%%~A"=="--console" set "DO_CONSOLE=1"
    if /I "%%~A"=="--reinstall" set "DO_REINSTALL=1"
)

if "%DO_REINSTALL%"=="1" (
    if exist "%VENV_DIR%" (
        echo [BNC-TEST] Removing existing .venv...
        rmdir /s /q "%VENV_DIR%"
    )
)

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import sys" >nul 2>&1
    if errorlevel 1 (
        echo [BNC-TEST] Existing .venv is broken or copied from another machine, recreating...
        rmdir /s /q "%VENV_DIR%"
    )
)

if not exist "%VENV_PY%" (
    echo [BNC-TEST] Creating virtual environment ^(.venv^)...
    set "BASE_PY="
    where py >nul 2>&1
    if !errorlevel! equ 0 (
        py -3.13 -c "import sys" >nul 2>&1
        if !errorlevel! equ 0 (
            set "BASE_PY=py -3.13"
        ) else (
            py -3 -c "import sys" >nul 2>&1
            if !errorlevel! equ 0 set "BASE_PY=py -3"
        )
    )
    if not defined BASE_PY (
        where python >nul 2>&1
        if !errorlevel! equ 0 set "BASE_PY=python"
    )
    if not defined BASE_PY (
        echo [ERROR] Python 3 was not found on this system!
        pause
        exit /b 1
    )
    !BASE_PY! -m venv "%VENV_DIR%"
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to create .venv!
        pause
        exit /b 1
    )
)

"%VENV_PY%" -c "import PyQt6, pyvisa, numpy, PIL, matplotlib, reportlab" >nul 2>&1
if errorlevel 1 (
    echo [BNC-TEST] Installing dependencies ^(requirements.txt^)...
    "%VENV_PY%" -m pip install --upgrade pip >nul 2>&1
    "%VENV_PY%" -m pip install -r "%REQ_FILE%"
    if errorlevel 1 (
        echo [ERROR] Package installation failed!
        pause
        exit /b 1
    )
)

if "%DO_SETUP_ONLY%"=="1" (
    echo [BNC-TEST] Setup ready ^(.venv^).
    exit /b 0
)

if "%DO_CONSOLE%"=="1" (
    "%VENV_PY%" -m bnctest.app
    exit /b %errorlevel%
) else (
    if exist "%VENV_PYW%" (
        start "" "%VENV_PYW%" -m bnctest.app
    ) else (
        start "" "%VENV_PY%" -m bnctest.app
    )
    exit /b 0
)
