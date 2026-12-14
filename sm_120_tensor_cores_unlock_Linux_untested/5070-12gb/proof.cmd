@echo off
rem proof.cmd -- the tensor-core demonstration in one step, from any folder (or double-click it).
rem   1. ..\run.cmd build (CMake: the programs, the modules, proof.exe), 2. runs demo\run_proof.ps1 (log: build\5070-12gb\demo\proof_log.txt)
setlocal
cd /d "%~dp0"
call "%~dp0..\run.cmd" build || exit /b 1
if not exist "%~dp0..\build\5070-12gb\demo\proof.exe" (
  echo proof.cmd: build\5070-12gb\demo\proof.exe is missing; proof.cmd needs an RTX 5070 build ^(set GPU_VARIANT=5070-12gb to force it^).
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0demo\run_proof.ps1"
set rc=%errorlevel%
rem pause only when double-clicked, so the window stays open
if not "%~1"=="" exit /b %rc%
echo %CMDCMDLINE% | find /i "%~f0" >nul
if not errorlevel 1 pause
exit /b %rc%
