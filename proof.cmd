@echo off
rem proof.cmd -- the tensor-core demonstration in one step, from any folder (or double-click it).
rem   1. builds build\tc_gemm.exe / build\vkprobe.exe if missing, 2. writes the SPIR-V modules if missing, 3. runs demo\run_proof.ps1 (log: build\demo\proof_log.txt)
setlocal
cd /d "%~dp0"
if not exist build\tc_gemm.exe call build.cmd || exit /b 1
if not exist build\bin\tc_gemm_fp8_w128x64x128e.spv (
  where python >nul 2>&1 && (python make_modules.py || exit /b 1) || ("%LOCALAPPDATA%\Programs\Python\Python313\python.exe" make_modules.py || exit /b 1)
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0demo\run_proof.ps1"
set rc=%errorlevel%
if "%~1"=="" if /i "%CMDCMDLINE:~0,8%"=="cmd /c """ pause
exit /b %rc%
