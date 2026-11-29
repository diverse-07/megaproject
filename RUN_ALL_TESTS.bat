@echo off
setlocal
title SignBridge — Verification Suite

cd /d "%~dp0"
echo === 1/4 Running Python ML Pipeline & ONNX Parity Tests ===
python -m unittest discover -s ml\tests -v
if errorlevel 1 (
    echo [FAIL] Python ML tests failed.
    pause
    exit /b 1
)

cd /d "%~dp0web"
echo.
echo === 2/4 Running TypeScript Strict Type Check ===
call npm run typecheck
if errorlevel 1 (
    echo [FAIL] TypeScript check failed.
    pause
    exit /b 1
)

echo.
echo === 3/4 Running Frontend Engine Unit Tests ===
call npm test
if errorlevel 1 (
    echo [FAIL] Vitest tests failed.
    pause
    exit /b 1
)

echo.
echo === 4/4 Running Production Build ===
call npm run build
if errorlevel 1 (
    echo [FAIL] Vite build failed.
    pause
    exit /b 1
)

echo.
echo All SignBridge ML and Web checks passed!
pause
