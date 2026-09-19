@echo off
setlocal EnableExtensions

echo Starting local-llm Web Control Panel...
echo.

cd /d "%~dp0.."
python run.py

pause
