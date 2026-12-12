@echo off
rem run.cmd -- THE TENSOR-CORE PATH, STANDALONE (2026-12-10): the whole road in order.
rem   1. python make_modules.py   our emitters write build\bin\tc_pack.spv, tc_gemm_fp8.spv, tc_gemm_f16_fast.spv, tc_gemm_f16.spv, tc_gemm_f16_plain.spv, ... (+ build\dis\*.txt)
rem   2. vkprobe.exe              the card's cooperative-matrix table: the 16x16x32 fp8 rows and the 16x16x16 f16 row are the shapes the GEMMs use
rem   3. tc_gemm.exe check        each product on the tensor cores vs the host (the integer dataset must be BIT-IDENTICAL): fp8, the fastest fp8 (fp8_w128x64x128e),
rem                               the fastest fp16 (f16_w128x64x64e), f16_fast, f16
rem   4. tc_gemm.exe rate         the rate on device-local buffers (TFLOP/s, 5 warm-ups + 20 launches, best and median) in the same order
rem Needs python 3 on the PATH and the two executables build.cmd writes into build\.  The executables are named with .\ on purpose: a bare name is
rem not found when the environment sets NoDefaultCurrentDirectoryInExePath (it was here), and the explicit path works everywhere.
setlocal
cd /d "%~dp0"
python make_modules.py || exit /b 1
.\build\vkprobe.exe || exit /b 1
.\build\tc_gemm.exe check fp8 %* || exit /b 1
.\build\tc_gemm.exe check fp8_w128x64x128e %* || exit /b 1
.\build\tc_gemm.exe check f16_w128x64x64e %* || exit /b 1
.\build\tc_gemm.exe check f16_fast %* || exit /b 1
.\build\tc_gemm.exe check f16 %* || exit /b 1
.\build\tc_gemm.exe rate fp8
.\build\tc_gemm.exe rate fp8_w128x64x128e
.\build\tc_gemm.exe rate f16_w128x64x64e
.\build\tc_gemm.exe rate f16_fast
.\build\tc_gemm.exe rate f16
endlocal
