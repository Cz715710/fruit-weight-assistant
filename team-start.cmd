@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" team_dev.py
) else (
  py -3.11 team_dev.py
)
if errorlevel 1 pause
