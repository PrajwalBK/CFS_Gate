@echo off
setlocal EnableDelayedExpansion
title GateVision AI Server

cd /d "%~dp0"

echo ======================================================================
echo                     GateVision AI Launcher
echo ======================================================================
echo.

:: 1. Ensure backend virtual environment exists
if not exist "backend\.venv\Scripts\python.exe" (
    echo [INFO] Python virtual environment not found. Running setup...
    call "%~dp0setup_and_run.bat" %*
    if !ERRORLEVEL! neq 0 (
        echo [ERROR] Setup failed with exit code !ERRORLEVEL!.
        pause
    )
    exit /b !ERRORLEVEL!
)

:: 2. Ensure frontend build exists
if not exist "frontend\dist\gate\browser\index.html" (
    echo [INFO] Frontend build not detected. Compiling Angular UI...
    call "%~dp0setup_and_run.bat" %*
    if !ERRORLEVEL! neq 0 (
        echo [ERROR] Setup failed with exit code !ERRORLEVEL!.
        pause
    )
    exit /b !ERRORLEVEL!
)

:: 3. Launch via PowerShell start script (preferred)
where powershell >nul 2>&1
if %ERRORLEVEL% equ 0 (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
    if !ERRORLEVEL! equ 0 exit /b 0
)

:: 4. Direct CMD fallback if PowerShell is unavailable or failed
echo [INFO] Starting backend directly via Python uvicorn...
set "PORT=8001"
:check_port
netstat -aon | findstr ":!PORT! " | findstr "LISTENING" >nul 2>&1
if !ERRORLEVEL! equ 0 (
    set /a PORT+=1
    goto check_port
)

start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://localhost:!PORT!"

cd /d "%~dp0backend"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port !PORT! --workers 1 --no-access-log

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Server exited with code %ERRORLEVEL%.
    pause
)
