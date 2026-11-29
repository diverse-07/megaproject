@echo off
setlocal
title SignBridge — Two-Way Sign Language Studio

cd /d "%~dp0web"

echo ========================================================
echo   SignBridge - Offline-Capable ISL + ASL + Custom Studio
echo ========================================================
echo.

where node >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Node.js was not found on PATH. Please install Node.js 20+ from https://nodejs.org/
    pause
    exit /b 1
)

if not exist "node_modules" (
    echo [1/3] Installing web dependencies ^(first time only^)...
    call npm install
    if errorlevel 1 (
        echo [ERROR] npm install failed.
        pause
        exit /b 1
    )
)

if not exist "dist" (
    echo [2/3] Building production SignBridge bundle ^(first time only^)...
    call npm run build
    if errorlevel 1 (
        echo [ERROR] Build failed.
        pause
        exit /b 1
    )
)

powershell -NoProfile -Command "$c = New-Object System.Net.Sockets.TcpClient; try { $c.Connect('127.0.0.1', 4174); $c.Close(); exit 0 } catch { exit 1 }"
if %errorlevel%==0 (
    echo SignBridge is already running at http://127.0.0.1:4174/
    start "" "http://127.0.0.1:4174/"
    echo Opened browser. You can close this window safely.
    timeout /t 4 >nul
    exit /b 0
)

echo [3/3] Starting SignBridge Studio at http://127.0.0.1:4174/ ...
echo Keep this window open while using SignBridge. Press Ctrl+C to stop.
echo.
start "" "http://127.0.0.1:4174/"
call npx vite preview --host 127.0.0.1 --port 4174 --strictPort
pause
