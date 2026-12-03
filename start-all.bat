@echo off
chcp 65001 >nul
REM Запускает бэкенд и фронтенд в отдельных окнах.
REM   start-all.bat          - демо-режим (быстрый старт)
REM   start-all.bat --clap   - CLAP-режим (нужен install-ml.bat)
setlocal
cd /d "%~dp0"

set "BACK=start-backend.bat"
if /i "%~1"=="--clap" set "BACK=start-backend-clap.bat"

if not exist "%BACK%" (
  echo [X] не найден %BACK%
  pause
  exit /b 1
)

echo == Запускаю бэкенд: %BACK% ==
start "SFX backend" cmd /k "%BACK%"

REM даём бэкенду подняться, чтобы фронтенд сразу видел /api
timeout /t 4 /nobreak >nul

echo == Запускаю фронтенд ==
start "SFX frontend" cmd /k "start-frontend.bat"

echo.
echo Открывайте http://localhost:5173
echo Закрыть: закройте оба окна "SFX backend" и "SFX frontend".
exit /b 0
