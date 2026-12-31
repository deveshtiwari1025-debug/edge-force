@echo off
rem EdgeForge CLI launcher for Windows CMD / PowerShell:
rem   edgeforge.cmd recommend --profile laptop-16gb-4gb-vram
setlocal
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -m cli.edgeforge %*
) else (
    python -m cli.edgeforge %*
)
exit /b %ERRORLEVEL%
