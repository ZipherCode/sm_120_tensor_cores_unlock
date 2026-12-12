@echo off
rem proof.cmd -- the tensor-core demonstration in one step, from any folder (or double-click it).
rem   1. ..\run.cmd build (CMake: the programs, the modules, proof.exe), 2. runs demo\run_proof.ps1 (log: build\5070-12gb\demo\proof_log.txt)
setlocal
cd /d "%~dp0"
call "%~dp0..\run.cmd" build || exit /b 1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0demo\run_proof.ps1"
set rc=%errorlevel%
if "%~1"=="" if /i "%CMDCMDLINE:~0,8%"=="cmd /c """ pause
exit /b %rc%
