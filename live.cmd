@echo off
rem live.cmd -- watch the tensor cores work through nvidia-smi, live (or double-click it).
rem   live.cmd [kernel] [seconds] [refresh_ms]      e.g.  live.cmd f16_w128x64x64e 30 250
rem   defaults: fp8_w128x64x128e, 20 s of load, a sample every 500 ms. Runs demo\live_smi.ps1.
setlocal
cd /d "%~dp0"
if not exist build\tc_gemm.exe call build.cmd || exit /b 1
if not exist build\bin\tc_gemm_fp8_w128x64x128e.spv (
  where python >nul 2>&1 && (python make_modules.py || exit /b 1) || ("%LOCALAPPDATA%\Programs\Python\Python313\python.exe" make_modules.py || exit /b 1)
)
set k=fp8_w128x64x128e& set s=20& set r=500
if not "%~1"=="" set k=%~1
if not "%~2"=="" set s=%~2
if not "%~3"=="" set r=%~3
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0demo\live_smi.ps1" -Kernel %k% -Seconds %s% -RefreshMs %r%
set rc=%errorlevel%
if "%~1"=="" if /i "%CMDCMDLINE:~0,8%"=="cmd /c """ pause
exit /b %rc%
