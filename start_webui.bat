@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
title BertVITS2pp WebUI
pushd "%~dp0" || exit /b 1

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "HOST=127.0.0.1"
set "PORT=18080"
if not "%~1"=="" set "PORT=%~1"
set "WORKERS=2"
if not "%~2"=="" set "WORKERS=%~2"
set "CONCURRENCY=2"
if not "%~3"=="" set "CONCURRENCY=%~3"
set "AUTO_SCHEDULE=0"
if /i "%AUTO_SCHEDULE%"=="1" (
    set "SCHEDULE_ARG=--auto-schedule"
    set "SCHEDULE_STATE=on"
) else (
    set "SCHEDULE_ARG="
    set "SCHEDULE_STATE=off"
)
set "THREADS_ARG="
set "THREADS_STATE=auto"
if defined THREADS set "THREADS_ARG=--threads %THREADS%"
if defined THREADS set "THREADS_STATE=%THREADS%"
set "PYTHON=%~dp0python-3.13.10-embed-amd64\python.exe"

if not exist "%PYTHON%" (
    echo [ERROR] Missing embedded Python: "%PYTHON%"
    pause
    popd
    exit /b 1
)

echo BertVITS2pp WebUI
echo   URL: http://%HOST%:%PORT%/ (concurrency=%CONCURRENCY%, workers=%WORKERS%, auto_schedule=%SCHEDULE_STATE%, threads=%THREADS_STATE%)
echo   Press Ctrl+C to stop. Close this window to stop the server.
echo.
"%PYTHON%" -X utf8 "ttswebui\server.py" --host %HOST% --port %PORT% --workers %WORKERS% --concurrency %CONCURRENCY% %SCHEDULE_ARG% %THREADS_ARG%
set "result=%errorlevel%"
if not "%result%"=="0" pause
popd
exit /b %result%
