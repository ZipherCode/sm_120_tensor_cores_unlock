# One build for both cards. Configure runs vkprobe to detect the GPU and builds the matching folder (5060-16gb or 5070-12gb) into build\<folder>\.
# Shared code (the two programs, the SPIR-V emitters, the Khronos headers) lives here at the root; each folder holds what is tuned per card.
# Normally driven by run.cmd. By hand:  cmake -S . -B build\cmake  [-DGPU_VARIANT=5070-12gb]  &&  cmake --build build\cmake --config Release
cmake_minimum_required(VERSION 3.20)
project(sm120_tensor_cores CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(VK_INCLUDES ${CMAKE_SOURCE_DIR}/third_party/Vulkan-Headers/include ${CMAKE_SOURCE_DIR}/third_party/Vulkan-Headers/include/vulkan)

# ---- which card? -DGPU_VARIANT=<folder> overrides; otherwise configure compiles and runs vkprobe.cpp (the shared probe) and reads the
# device name from its "== device N: <name> ..." lines.
set(GPU_VARIANT "" CACHE STRING "5060-16gb or 5070-12gb; empty = detect the card with vkprobe")
if(NOT GPU_VARIANT)
  unset(PROBE_RUN CACHE)
  unset(PROBE_COMPILED CACHE)
  try_run(PROBE_RUN PROBE_COMPILED ${CMAKE_BINARY_DIR}/probe ${CMAKE_SOURCE_DIR}/vkprobe.cpp
          CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${CMAKE_SOURCE_DIR}/third_party/Vulkan-Headers/include\;${CMAKE_SOURCE_DIR}/third_party/Vulkan-Headers/include/vulkan"
          COMPILE_OUTPUT_VARIABLE PROBE_LOG RUN_OUTPUT_VARIABLE PROBE_OUT)
  if(NOT PROBE_COMPILED)
    message(FATAL_ERROR "could not compile vkprobe.cpp:\n${PROBE_LOG}")
  endif()
  if(NOT PROBE_RUN EQUAL 0)
    message(FATAL_ERROR "vkprobe could not reach a Vulkan device:\n${PROBE_OUT}\nIs the NVIDIA driver installed? To pick a folder by hand: set GPU_VARIANT=5060-16gb (or 5070-12gb) before run.cmd")
  endif()
  string(REGEX MATCHALL "== device [0-9]+: [^\n]*" PROBE_DEVICES "${PROBE_OUT}")
  set(GPU_VARIANT_USED "")
  foreach(dev ${PROBE_DEVICES})
    if(NOT GPU_VARIANT_USED AND dev MATCHES "RTX 5060")
      set(GPU_VARIANT_USED 5060-16gb)
    elseif(NOT GPU_VARIANT_USED AND dev MATCHES "RTX 5070")
      set(GPU_VARIANT_USED 5070-12gb)
    endif()
  endforeach()
  if(NOT GPU_VARIANT_USED)
    message(FATAL_ERROR "no supported GPU found. vkprobe saw: ${PROBE_DEVICES}\n"
                        "The folders here are for the RTX 5060 Ti (5060-16gb) and the RTX 5070 (5070-12gb). "
                        "To try one anyway: set GPU_VARIANT=5060-16gb (or 5070-12gb) before run.cmd")
  endif()
  message(STATUS "GPU (vkprobe): ${PROBE_DEVICES} -> ${GPU_VARIANT_USED}")
else()
  set(GPU_VARIANT_USED ${GPU_VARIANT})
  message(STATUS "GPU folder chosen by hand: ${GPU_VARIANT_USED}")
endif()
if(NOT EXISTS ${CMAKE_SOURCE_DIR}/${GPU_VARIANT_USED}/make_modules.py)
  message(FATAL_ERROR "no folder '${GPU_VARIANT_USED}' here")
endif()
set(VARIANT_DIR ${CMAKE_SOURCE_DIR}/${GPU_VARIANT_USED})
set(OUT_DIR ${CMAKE_SOURCE_DIR}/build/${GPU_VARIANT_USED})
file(WRITE ${CMAKE_BINARY_DIR}/variant.txt "${GPU_VARIANT_USED}\n")   # run.cmd reads this to find the folder's run.cmd

# ---- helpers: every executable lands in build\<folder>\[sub], in every configuration
function(tc_executable name sub)
  add_executable(${name} ${ARGN})
  target_include_directories(${name} PRIVATE ${VK_INCLUDES} ${CMAKE_SOURCE_DIR})
  if(MSVC)
    target_compile_options(${name} PRIVATE /utf-8 /EHsc)
  endif()
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${OUT_DIR}/${sub})
  foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY_${cfg} ${OUT_DIR}/${sub})
  endforeach()
endfunction()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
function(tc_python_step name script)   # run a generator with the shared emitters (spirv\) importable and no bytecode left in the sources
  add_custom_target(${name} ALL
    COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_SOURCE_DIR}/spirv PYTHONDONTWRITEBYTECODE=1 ${Python3_EXECUTABLE} ${script} ${ARGN}
    WORKING_DIRECTORY ${VARIANT_DIR} VERBATIM)
endfunction()

# ---- shared: the two programs, and the card's SPIR-V modules from its own make_modules.py
tc_executable(vkprobe "" vkprobe.cpp)
tc_executable(tc_gemm "" tc_gemm.cpp)
tc_python_step(modules ${VARIANT_DIR}/make_modules.py)

# ---- anything only this card's folder has
if(EXISTS ${VARIANT_DIR}/CMakeLists.txt)
  add_subdirectory(${VARIANT_DIR} ${CMAKE_BINARY_DIR}/${GPU_VARIANT_USED})
endif()
