@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -c "import drain3.template_miner" 2>nul
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
)
".venv\Scripts\python.exe" -X utf8 server.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo Launch failed. Check Python 3.11+ and pip connectivity.
pause
exit /b 1
