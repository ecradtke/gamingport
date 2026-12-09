@echo off
rem Runs scripts\install-llama.ps1, e.g.  scripts\install-llama.cmd -Cuda 13
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-llama.ps1" %*
exit /b %ERRORLEVEL%
