@echo off
rem One-click start on Windows: gets uv if it is missing, then runs the player.
setlocal
cd /d "%~dp0"
set "UV_VERSION=0.9.8"

set "UV=uv"
where uv >nul 2>nul && goto run
set "UV=%~dp0.uv\uv.exe"
if exist "%UV%" goto run

echo Installing uv %UV_VERSION% into this folder...
set "UV_UNMANAGED_INSTALL=%~dp0.uv"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference = 'Stop'; irm https://astral.sh/uv/%UV_VERSION%/install.ps1 | iex"
if exist "%UV%" goto run
echo.
echo Error: uv could not be installed. Check your internet connection.
goto failed

:run
echo Starting Moodify. The first start downloads about 500 MB and can take several minutes.
echo Your browser will open by itself. Use the stop button on the page to end it.
"%UV%" run --frozen --no-default-groups emotion-player %*
if not errorlevel 1 exit /b 0
echo.
echo Error: the player stopped unexpectedly. The messages above explain why.
echo If they mention a DLL, install the Microsoft Visual C++ Redistributable:
echo https://aka.ms/vs/17/release/vc_redist.x64.exe

:failed
pause
exit /b 1
