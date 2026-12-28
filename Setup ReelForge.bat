@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>nul || (echo Install uv and reopen Setup. See docs\SETUP.md. & pause & exit /b 1)
uv run --no-project --python 3.11 -m scripts.setup setup %*
if errorlevel 1 (pause & exit /b 1)
