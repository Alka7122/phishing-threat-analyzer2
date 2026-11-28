@echo off
setlocal
cd /d "%~dp0"
set "PROJECT_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PROJECT_PYTHON%" set "PROJECT_PYTHON=C:\Users\alous\Documents\Codex\2026-11-01\review-this-project-for-bugs-and\work\review-venv\Scripts\python.exe"
if exist "%PROJECT_PYTHON%" (
  "%PROJECT_PYTHON%" -B -m app.web
) else (
  python -B -m app.web
)
if errorlevel 1 pause
