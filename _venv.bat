@echo off
REM ============================================================
REM  Общий помощник для остальных .bat: включает venv проекта.
REM  Не запускать вручную — вызывается через  call _venv.bat
REM
REM  Зачем: скрипты раньше звали голые `pip` и `uvicorn`, и всё
REM  уходило в системный Python. Здесь ищем окружение по порядку:
REM    SFX_VENV -> .venv-clap -> .venv -> venv -> (системный python)
REM ============================================================
set "SFX_PY="
set "SFX_PYTHON=%CD%"

REM 1. явно заданное окружение
if defined SFX_VENV (
  if exist "%SFX_VENV%\Scripts\python.exe" (
    set "SFX_PY=%SFX_VENV%\Scripts\python.exe"
    goto :found
  )
  echo [!] SFX_VENV задан, но не найден: %SFX_VENV%\Scripts\python.exe
)

REM 2. стандартные имена в корне проекта
for %%v in (.venv-clap .venv venv) do (
  if not defined SFX_PY (
    if exist "%~dp0%%v\Scripts\python.exe" (
      set "SFX_PY=%~dp0%%v\Scripts\python.exe"
      set "VIRTUAL_ENV=%~dp0%%v"
    )
  )
)

:found
if defined SFX_PY (
  echo [venv] %SFX_PY%
  REM put на случай, если внутри venv окажутся консольные .exe
  set "PATH=%VIRTUAL_ENV%\Scripts;%PATH%"
) else (
  echo [venv] не найдено, использую системный python
  set "SFX_PY=python"
)
exit /b 0
