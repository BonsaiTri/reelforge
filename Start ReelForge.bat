@echo off
setlocal
cd /d "%~dp0"
for %%P in (A B C) do (
  findstr /x "%%P" .venv-reelforge\profile >nul 2>nul && (
    ".venv-reelforge\%%P\Scripts\python.exe" -m scripts.setup start
    if errorlevel 1 (pause & exit /b 1)
    exit /b 0
  )
)
echo Run Setup ReelForge.bat first.
pause
exit /b 1
