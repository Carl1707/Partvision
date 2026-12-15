@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m recognition_gui
) else (
    uv run --locked python -m recognition_gui
)
if errorlevel 1 pause
