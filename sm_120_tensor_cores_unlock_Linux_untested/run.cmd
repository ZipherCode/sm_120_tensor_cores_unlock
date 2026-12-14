@echo off
rem run.cmd -- the one entry point. Detects the GPU (vkprobe, via CMake), builds the matching folder, then runs it.
rem   run.cmd              build + run the card's road (the kernel checks, then the rates)
rem   run.cmd build        build only
rem   set GPU_VARIANT=5070-12gb   (or 5060-16gb) before running to override detection
rem Needs: Visual Studio 2022 (or Build Tools) with the C++ workload and CMake, Python 3. Outputs go under build\<folder>\.
setlocal
cd /d "%~dp0"
set "VSROOT="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" for /f "usebackq delims=" %%i in (`"%VSWHERE%" -products * -version [17.0^,18.0^) -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -latest -property installationPath`) do set "VSROOT=%%i"
if not defined VSROOT (
  echo run.cmd: Visual Studio 2022 with the "Desktop development with C++" workload was not found. Install the VS 2022 Build Tools.
  exit /b 1
)
where cmake >nul 2>&1 || set "PATH=%PATH%;%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
where cmake >nul 2>&1
if errorlevel 1 echo run.cmd: cmake not found on PATH or in the Visual Studio install. Install CMake or the VS "C++ CMake tools" component.
if errorlevel 1 exit /b 1
rem the Microsoft Store stub also answers to "python": ask the py launcher for a real interpreter first, else let CMake search
set "PYARG="
for /f "usebackq delims=" %%p in (`py -3 -c "import sys; print(sys.executable)" 2^>nul`) do set "PYARG=-DPython3_EXECUTABLE=%%p"
rem an empty -D clears a folder chosen on an earlier run
set "GV=-DGPU_VARIANT="
if defined GPU_VARIANT set "GV=-DGPU_VARIANT=%GPU_VARIANT%"
if not exist build mkdir build
cmake -S . -B build\cmake -G "Visual Studio 17 2022" -A x64 %GV% %PYARG% >build\cmake.log 2>&1
if errorlevel 1 (type build\cmake.log & echo run.cmd: CMake configure failed. & exit /b 1)
set "VARIANT=" & set "DETECTED="
for /f "usebackq delims=" %%v in ("build\cmake\variant.txt") do set "VARIANT=%%v"
for /f "usebackq delims=" %%v in ("build\cmake\detected.txt") do set "DETECTED=%%v"
if defined GPU_VARIANT (
  if defined DETECTED (echo [run] GPU folder: forced %VARIANT%, detected %DETECTED%) else (echo [run] GPU folder: forced %VARIANT%, detected none)
) else (
  echo [run] GPU folder: %VARIANT%
)
cmake --build build\cmake --config Release -- /nologo /verbosity:minimal
if errorlevel 1 (echo run.cmd: build failed. & exit /b 1)
if /i "%~1"=="build" exit /b 0
call "%~dp0%VARIANT%\run.cmd" %*
exit /b %errorlevel%
