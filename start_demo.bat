@echo off
title AI-Driven Academic Project Validation Framework
color 0B
cls
echo =====================================================================
echo   AI-DRIVEN ACADEMIC PROJECT VALIDATION FRAMEWORK
echo   Semantic Research, Originality, Novelty & Feasibility Analysis
echo =====================================================================
echo.
echo Starting Unified Backend & Frontend services...
echo.

:: Check for backend venv
if not exist "backend\venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found in backend\venv!
    pause
    exit /b 1
)

:: Start Backend in new window
echo [1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "Backend - FastAPI Server (Port 8000)" cmd /k "cd /d "%~dp0backend" && .\venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000"

:: Wait for backend to be healthy
echo Waiting for backend service initialization...
powershell -Command "$timeout = 20; $start = Get-Date; while ((Get-Date) -lt $start.AddSeconds($timeout)) { try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -Method Get -TimeoutSec 1; if ($r.status -eq 'healthy') { Write-Host 'Backend is healthy!'; exit 0 } } catch { Start-Sleep -Milliseconds 500 } }; Write-Host 'Proceeding to start frontend...'"

:: Start Frontend in new window
echo [2/2] Starting React Frontend on http://localhost:5173 ...
start "Frontend - Vite Dev Server (Port 5173)" cmd /k "cd /d "%~dp0frontend" && npm run dev"

:: Wait 2 seconds and open browser
timeout /t 2 /nobreak >nul
echo.
echo Launching Framework Dashboard in default browser...
start http://localhost:5173

echo.
echo =====================================================================
echo   ALL SERVICES ARE RUNNING!
echo   Framework Dashboard: http://localhost:5173
echo   Interactive API Docs: http://localhost:8000/docs
echo =====================================================================
echo.
echo Leave this window open, or press any key to close the launcher.
pause >nul
