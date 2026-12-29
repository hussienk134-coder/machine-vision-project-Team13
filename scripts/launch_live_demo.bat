@echo off
cd /d "%~dp0\.."
".venv\Scripts\python.exe" scripts\live_demo.py --interactive
pause
