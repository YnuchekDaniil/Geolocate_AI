@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo .venv\Scripts\python.exe was not found.
    pause
    exit /b 1
)
if /I "%~1"=="--check" goto check
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 %*
if errorlevel 1 pause
exit /b

:check
".venv\Scripts\python.exe" -m evaluation.check_project_setup
exit /b %errorlevel%
