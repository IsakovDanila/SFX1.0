@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

REM ============================================================
REM  Базовые зависимости. CLAP НЕ ставится — для него install-ml.bat
REM ============================================================

call _venv.bat
if not defined SFX_PY set "SFX_PY=python"

echo == [1/3] Python-зависимости ==
"%SFX_PY%" -m pip install --upgrade pip
"%SFX_PY%" -m pip install -r backend\requirements.txt
if errorlevel 1 goto fail

echo == [2/3] Демо-звуки ==
"%SFX_PY%" scripts\generate_demo_sounds.py

echo == [3/3] Node-зависимости ==
pushd frontend
where npm >nul 2>&1
if errorlevel 1 (
  echo [X] npm не найден. Установите Node.js: https://nodejs.org
  popd
  goto fail
)
call npm install
if errorlevel 1 ( popd & goto fail )
popd

echo.
echo Готово. Запуск: start-backend.bat и start-frontend.bat
echo CLAP-режим: install-ml.bat, затем start-backend-clap.bat
pause
exit /b 0

:fail
echo.
echo [X] Установка не завершилась. Смотрите сообщение выше.
pause
exit /b 1
