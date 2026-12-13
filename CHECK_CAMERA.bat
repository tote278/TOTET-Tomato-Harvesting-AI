@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m harvest_ai.v5_rgbd.launcher check
exit /b %errorlevel%
