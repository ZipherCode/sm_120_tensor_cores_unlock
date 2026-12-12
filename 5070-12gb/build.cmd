@echo off
rem build.cmd -- THE TENSOR-CORE PATH, STANDALONE (2026-12-10): builds build\vkprobe.exe (the card's cooperative-matrix table) and build\tc_gemm.exe
rem (the fp8 / fp16 cooperative-matrix GEMMs on the tensor cores) with MSVC alone.  No Vulkan SDK, no import library: the loader vulkan-1.dll
rem that Windows ships is loaded at run time; the Khronos headers are in third_party\Vulkan-Headers (Apache-2.0 OR MIT, with their licenses).
rem Needs: Visual Studio 2022 Build Tools (adjust the vcvars64 path below if yours differs).
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 echo could not find vcvars64.bat: set the path in build.cmd && exit /b 1
cd /d "%~dp0"
if not exist build mkdir build
cl.exe /std:c++17 /EHsc /O2 /nologo /utf-8 /I third_party\Vulkan-Headers\include /I third_party\Vulkan-Headers\include\vulkan vkprobe.cpp /Fobuild\ /Fe:build\vkprobe.exe
if errorlevel 1 echo BUILD FAILED: vkprobe && exit /b 1
cl.exe /std:c++17 /EHsc /O2 /nologo /utf-8 /I third_party\Vulkan-Headers\include /I third_party\Vulkan-Headers\include\vulkan tc_gemm.cpp /Fobuild\ /Fe:build\tc_gemm.exe
if errorlevel 1 echo BUILD FAILED: tc_gemm && exit /b 1
del /q build\vkprobe.obj build\tc_gemm.obj >nul 2>&1
echo BUILD OK: build\vkprobe.exe build\tc_gemm.exe
endlocal
