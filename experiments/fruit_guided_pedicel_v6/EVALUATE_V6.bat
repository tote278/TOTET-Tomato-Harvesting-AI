@echo off
setlocal
set "PYTHONUTF8=1"
"%~dp0..\..\.venv\Scripts\python.exe" "%~dp0pipeline_v6.py" evaluate %*
exit /b %ERRORLEVEL%
