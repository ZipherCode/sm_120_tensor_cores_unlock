@echo off
rem build_physics.cmd -- builds build\physics_exercise\physics.exe with MSVC; it includes ..\tc_gemm.cpp for the device setup (the tensor-core path, verbatim).
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 echo could not find vcvars64.bat: set the path in build_physics.cmd && exit /b 1
cd /d "%~dp0"
if not exist ..\build\physics_exercise mkdir ..\build\physics_exercise
cl.exe /std:c++17 /EHsc /O2 /arch:AVX2 /nologo /utf-8 /I ..\third_party\Vulkan-Headers\include /I ..\third_party\Vulkan-Headers\include\vulkan physics.cpp /Fo..\build\physics_exercise\ /Fe:..\build\physics_exercise\physics.exe /link user32.lib gdi32.lib
if errorlevel 1 echo BUILD FAILED: physics && exit /b 1
del /q ..\build\physics_exercise\physics.obj >nul 2>&1
echo BUILD OK: build\physics_exercise\physics.exe
endlocal
