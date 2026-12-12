@echo off
rem live.cmd -- watch the tensor cores work through nvidia-smi, live (or double-click it).
rem   live.cmd [kernel] [seconds] [refresh_ms]      e.g.  live.cmd f16_w128x64x64e 30 250
rem   defaults: fp8_w128x64x128e, 20 s of load, a sample every 500 ms. Runs demo\live_smi.ps1.
setlocal
cd /d "%~dp0"
call "%~dp0..\run.cmd" build || exit /b 1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0demo\live_smi.ps1" -Kernel %k% -Seconds %s% -RefreshMs %r%
set rc=%errorlevel%
if "%~1"=="" if /i "%CMDCMDLINE:~0,8%"=="cmd /c """ pause
exit /b %rc%
