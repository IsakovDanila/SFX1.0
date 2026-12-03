@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0frontend"

where npm >nul 2>&1
if errorlevel 1 (
  echo [X] npm не найден в PATH. Установите Node.js: https://nodejs.org
  pause
  exit /b 1
)

if not exist "node_modules" (
  echo == Первый запуск: ставлю зависимости ==
  call npm install
  if errorlevel 1 ( echo [X] npm install не удался & pause & exit /b 1 )
)

echo == Фронтенд ==
echo    http://localhost:5173
echo.
call npm run dev
