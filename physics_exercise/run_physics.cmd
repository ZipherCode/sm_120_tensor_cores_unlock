@echo off
rem run_physics.cmd -- the physics exercise in one step, from any folder (or double-click it).
rem   1. builds ..\build\tc_gemm.exe and writes ..\build\bin\*.spv if missing (the shipped fp16 tensor-core kernel is used unchanged)
rem   2. writes this folder's modules (gen_physics.py -> ..\build\physics_exercise\bin, dis) and builds physics.exe there
rem   3. bench: the numbers, GPU-timestamped (also written to ..\build\physics_exercise\physics_log.txt)
rem   4. the window: the same wave tank twice, stock on the left, tensor cores on the right.   "run_physics.cmd bench" stops after step 3.
setlocal
cd /d "%~dp0"
set OUT=%~dp0..\build\physics_exercise
rem the Microsoft Store stub also answers to "python": prefer a real install, then the py launcher, then whatever python is
set PY=python
where py >nul 2>&1 && set PY=py -3
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not exist ..\build\tc_gemm.exe call ..\build.cmd || exit /b 1
if not exist ..\build\bin\tc_gemm_f16_w128x64x64e.spv (pushd .. & %PY% make_modules.py & popd)
if not exist ..\build\bin\tc_gemm_f16_w128x64x64e.spv echo could not write ..\build\bin\tc_gemm_f16_w128x64x64e.spv (python make_modules.py) && exit /b 1
%PY% gen_physics.py || exit /b 1
call "%~dp0build_physics.cmd" || exit /b 1
"%OUT%\physics.exe" bench 2048 512 > "%OUT%\physics_log.txt"
set rc=%errorlevel%
findstr /b /c:"[bench]" /c:"RESULT" /c:"====" "%OUT%\physics_log.txt"
if not "%rc%"=="0" echo BENCH FAILED: see %OUT%\physics_log.txt && exit /b %rc%
if /i "%~1"=="bench" exit /b 0
echo.
echo opening the window: Space pause, R restart, Esc quit
"%OUT%\physics.exe" 2048
exit /b %errorlevel%
