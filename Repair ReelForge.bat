@echo off
setlocal
cd /d "%~dp0"
uv run --no-project --python 3.11 -m scripts.setup repair %*
if errorlevel 1 (pause & exit /b 1)
