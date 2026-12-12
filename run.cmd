@echo off
rem run.cmd -- the one entry point. Detects the GPU (vkprobe, via CMake), builds the matching folder, then runs it.
rem   run.cmd              build + run the card's road (the kernel checks, then the rates)
rem   run.cmd build        build only
rem   set GPU_VARIANT=5070-12gb   (or 5060-16gb) before running to skip detection
rem Needs: Visual Studio 2022 Build Tools (C++ and CMake), Python 3. Outputs go under build\<folder>\.
setlocal
cd /d "%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 echo could not find vcvars64.bat: set the path in run.cmd && exit /b 1
where cmake >nul 2>&1 || set "PATH=%PATH%;C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
rem the Microsoft Store stub also answers to "python": prefer a real install
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" set "PATH=%LOCALAPPDATA%\Programs\Python\Python313;%PATH%"
set "GV="
rem an empty -D clears a folder chosen on an earlier run, so detection is the default again
set "GV=-DGPU_VARIANT="
if defined GPU_VARIANT set "GV=-DGPU_VARIANT=%GPU_VARIANT%"
cmake -S . -B build\cmake -G "Visual Studio 17 2022" -A x64 %GV% >build\cmake.log 2>&1
if errorlevel 1 (type build\cmake.log & echo CMAKE CONFIGURE FAILED & exit /b 1)
for /f "usebackq delims=" %%v in ("build\cmake\variant.txt") do set "VARIANT=%%v"
echo [run] GPU folder: %VARIANT%
cmake --build build\cmake --config Release -- /nologo /verbosity:minimal
if errorlevel 1 echo BUILD FAILED && exit /b 1
if /i "%~1"=="build" exit /b 0
call "%~dp0%VARIANT%\run.cmd" %*
exit /b %errorlevel%
