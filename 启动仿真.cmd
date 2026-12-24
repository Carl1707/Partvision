@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 -m partvision.main %*
) else if exist ".runtime\tools\bin\uv.exe" (
    ".runtime\tools\bin\uv.exe" run --locked python -X utf8 -m partvision.main %*
) else (
    uv run --locked python -X utf8 -m partvision.main %*
)
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
