@echo off
rem run_physics.cmd -- the physics exercise in one step (or double-click it). RTX 5070 only.
rem   1. ..\..\run.cmd build: CMake detects the card and builds the programs, the shipped kernels, this folder's modules (gen_physics.py) and physics.exe
rem   2. bench: the numbers, GPU-timestamped (also written to build\5070-12gb\physics_exercise\physics_log.txt)
rem   3. the window: the same wave tank twice, stock on the left, tensor cores on the right.   "run_physics.cmd bench" stops after step 2.
setlocal
set "OUT=%~dp0..\..\build\5070-12gb\physics_exercise"
call "%~dp0..\..\run.cmd" build || exit /b 1
if not exist "%OUT%\physics.exe" (
  echo run_physics.cmd: build\5070-12gb\physics_exercise\physics.exe is missing; the physics exercise needs an RTX 5070 build ^(set GPU_VARIANT=5070-12gb to force it^).
  exit /b 1
)
"%OUT%\physics.exe" bench 2048 512 > "%OUT%\physics_log.txt"
set rc=%errorlevel%
findstr /b /c:"[bench]" /c:"RESULT" /c:"====" "%OUT%\physics_log.txt"
if not "%rc%"=="0" echo BENCH FAILED: see %OUT%\physics_log.txt
if not "%rc%"=="0" exit /b %rc%
if /i "%~1"=="bench" exit /b 0
echo.
echo opening the window: Space pause, R restart, Esc quit
"%OUT%\physics.exe" 2048
exit /b %errorlevel%
