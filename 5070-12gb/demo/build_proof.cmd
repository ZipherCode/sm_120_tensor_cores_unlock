@echo off
rem build_proof.cmd -- builds build\demo\proof.exe (the adversarial harness) with MSVC; it includes ..\tc_gemm.cpp for the device setup.
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 echo could not find vcvars64.bat && exit /b 1
cd /d "%~dp0"
if not exist ..\build\demo mkdir ..\build\demo
cl.exe /std:c++17 /EHsc /O2 /arch:AVX2 /nologo /utf-8 /I ..\third_party\Vulkan-Headers\include /I ..\third_party\Vulkan-Headers\include\vulkan proof.cpp /Fo..\build\demo\ /Fe:..\build\demo\proof.exe
if errorlevel 1 echo BUILD FAILED: proof && exit /b 1
del /q ..\build\demo\proof.obj >nul 2>&1
echo BUILD OK: build\demo\proof.exe
endlocal
