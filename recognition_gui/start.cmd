@echo off
setlocal
pushd "%~dp0.." || exit /b 1
set "PYTHONUTF8=1"
set "entry=recognition_gui"
if /i "%~1"=="simulation" set "entry=partvision.main"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 -m %entry%
) else (
    uv run --locked python -X utf8 -m %entry%
)
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
