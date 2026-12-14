@echo off
rem 5070-12gb\live.cmd -- watch the tensor cores work through nvidia-smi, live. Run it through the root live.cmd, which detects the card and builds first.
rem   live.cmd [kernel] [seconds] [refresh_ms]      e.g.  live.cmd f16_w128x64x64e 30 250
rem   defaults: fp8_w128x64x128e, 20 s of load, a sample every 500 ms. Runs demo\live_smi.ps1.
setlocal
cd /d "%~dp0"
if "%~1"=="" (set "k=fp8_w128x64x128e") else (set "k=%~1")
if "%~2"=="" (set "s=20") else (set "s=%~2")
if "%~3"=="" (set "r=500") else (set "r=%~3")
if not exist "%~dp0..\build\5070-12gb\demo\proof.exe" (
  echo 5070-12gb\live.cmd: build\5070-12gb\demo\proof.exe is missing; run the root live.cmd, which builds first.
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0demo\live_smi.ps1" -Kernel %k% -Seconds %s% -RefreshMs %r%
set rc=%errorlevel%
rem pause only when double-clicked, so the window stays open
if not "%~1"=="" exit /b %rc%
echo %CMDCMDLINE% | find /i "%~f0" >nul
if not errorlevel 1 pause
exit /b %rc%
