@echo off
rem physics.cmd -- dispatcher. Builds (run.cmd build detects the GPU), then runs <detected folder>\physics_exercise\run_physics.cmd with the same arguments.
rem   physics.cmd [bench]
rem Fails if the detected card's folder has no physics exercise (the RTX 5060 has none). GPU_VARIANT=5070-12gb forces a folder.
setlocal
cd /d "%~dp0"
call "%~dp0run.cmd" build || exit /b 1
set "VARIANT="
for /f "usebackq delims=" %%v in ("build\cmake\variant.txt") do set "VARIANT=%%v"
if not exist "%~dp0%VARIANT%\physics_exercise\run_physics.cmd" (
  echo physics.cmd: not available for %VARIANT%; it needs an RTX 5070 ^(set GPU_VARIANT=5070-12gb to force it^).
  exit /b 1
)
call "%~dp0%VARIANT%\physics_exercise\run_physics.cmd" %*
set rc=%errorlevel%
rem keep the window open only when double-clicked
if not "%~1"=="" exit /b %rc%
echo %CMDCMDLINE% | find /i "%~f0" >nul
if not errorlevel 1 pause
exit /b %rc%
