@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Existing workspace Python environment was not found.
    exit /b 1
)
".venv\Scripts\python.exe" -m harvest_ai.v5_rgbd serve --port 8796 --device auto --harvest --v62-live %*
exit /b %errorlevel%
