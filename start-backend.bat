@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
call _venv.bat

echo == Бэкенд (демо-режим, без CLAP) ==
echo    http://localhost:8000/api/health
echo.
"%SFX_PY%" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --app-dir backend
