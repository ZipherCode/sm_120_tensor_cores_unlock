# One build for both cards. Configure runs vkprobe to detect the GPU and builds the matching folder (5060-16gb or 5070-12gb) into build\<folder>\.
# Shared code (the two programs, the SPIR-V emitters, the Khronos headers) lives here at the root; each folder holds what is tuned per card.
# Normally driven by run.cmd on Windows or bash run.sh on Linux.
cmake_minimum_required(VERSION 3.20)
project(sm120_tensor_cores CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(VK_INCLUDES ${CMAKE_SOURCE_DIR}/third_party/Vulkan-Headers/include ${CMAKE_SOURCE_DIR}/third_party/Vulkan-Headers/include/vulkan)

# The standalone probe also works on machines without a usable GPU or Python.
option(TC_PROBE_ONLY "Build just vkprobe, without running device detection at configure time" OFF)
if(TC_PROBE_ONLY)
  add_executable(vkprobe vkprobe.cpp)
  set_target_properties(vkprobe PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
  target_include_directories(vkprobe PRIVATE ${VK_INCLUDES})
  target_link_libraries(vkprobe PRIVATE ${CMAKE_DL_LIBS})
  return()
endif()

# Use the same device as the runner, including TC_DEVICE on multi-GPU systems.
# -DGPU_VARIANT=<folder> overrides the result (and tolerates a failing probe).
set(GPU_VARIANT "" CACHE STRING "5060-16gb or 5070-12gb; empty = use the card vkprobe detects")
if(NOT GPU_VARIANT STREQUAL "" AND NOT GPU_VARIANT MATCHES "^(5060-16gb|5070-12gb)$")
  message(FATAL_ERROR "Invalid GPU_VARIANT '${GPU_VARIANT}'. Choose 5060-16gb or 5070-12gb.")
endif()
unset(PROBE_RUN CACHE)
unset(PROBE_COMPILED CACHE)
if(CMAKE_CROSSCOMPILING)
  if(NOT GPU_VARIANT)
    message(FATAL_ERROR "Cross builds need -DGPU_VARIANT=5060-16gb or -DGPU_VARIANT=5070-12gb")
  endif()
else()
  try_run(PROBE_RUN PROBE_COMPILED "${CMAKE_BINARY_DIR}/probe" "${CMAKE_SOURCE_DIR}/vkprobe.cpp"
          CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${CMAKE_SOURCE_DIR}/third_party/Vulkan-Headers/include\;${CMAKE_SOURCE_DIR}/third_party/Vulkan-Headers/include/vulkan"
          LINK_LIBRARIES ${CMAKE_DL_LIBS}
          COMPILE_OUTPUT_VARIABLE PROBE_LOG RUN_OUTPUT_VARIABLE PROBE_OUT)
endif()
set(GPU_DETECTED "")
if(PROBE_COMPILED AND PROBE_RUN STREQUAL "0")
  string(REGEX MATCH "would use device [0-9]+: [^\r\n]*" PROBE_SELECTED "${PROBE_OUT}")
  if(PROBE_SELECTED MATCHES "RTX 5060")
    set(GPU_DETECTED 5060-16gb)
  elseif(PROBE_SELECTED MATCHES "RTX 5070")
    set(GPU_DETECTED 5070-12gb)
  endif()
endif()
if(GPU_VARIANT)
  set(GPU_VARIANT_USED ${GPU_VARIANT})
  if(GPU_DETECTED)
    message(STATUS "GPU folder: forced ${GPU_VARIANT_USED}, detected ${GPU_DETECTED}")
  else()
    message(STATUS "GPU folder: forced ${GPU_VARIANT_USED}, detected none")
  endif()
else()
  if(NOT PROBE_COMPILED)
    message(FATAL_ERROR "could not compile vkprobe.cpp:\n${PROBE_LOG}")
  endif()
  if(NOT PROBE_RUN STREQUAL "0")
    message(FATAL_ERROR "vkprobe could not reach a Vulkan device:\n${PROBE_OUT}\nCheck the Vulkan loader, NVIDIA driver and TC_DEVICE. For a build without a GPU, set GPU_VARIANT=5060-16gb or 5070-12gb.")
  endif()
  if(NOT GPU_DETECTED)
    message(FATAL_ERROR "no supported GPU found. vkprobe reported:\n${PROBE_OUT}\n"
                        "Select a usable RTX 5060 or RTX 5070 with TC_DEVICE, or set GPU_VARIANT=5060-16gb or 5070-12gb to force a build.")
  endif()
  set(GPU_VARIANT_USED ${GPU_DETECTED})
  message(STATUS "GPU (vkprobe): tc_gemm ${PROBE_SELECTED} -> ${GPU_VARIANT_USED}")
endif()
if(NOT IS_DIRECTORY ${CMAKE_SOURCE_DIR}/${GPU_VARIANT_USED})
  message(FATAL_ERROR "no folder '${GPU_VARIANT_USED}' here (expected 5060-16gb or 5070-12gb)")
endif()
set(VARIANT_DIR ${CMAKE_SOURCE_DIR}/${GPU_VARIANT_USED})
set(OUT_DIR ${CMAKE_SOURCE_DIR}/build/${GPU_VARIANT_USED})
file(MAKE_DIRECTORY ${OUT_DIR})
file(WRITE ${CMAKE_BINARY_DIR}/variant.txt "${GPU_VARIANT_USED}\n")      # run.cmd reads these two
file(WRITE ${CMAKE_BINARY_DIR}/detected.txt "${GPU_DETECTED}\n")

# ---- helpers: every executable lands in build\<folder>\[sub], in every configuration
function(tc_executable name sub)
  add_executable(${name} ${ARGN})
  target_include_directories(${name} PRIVATE ${VK_INCLUDES} ${CMAKE_SOURCE_DIR})
  target_link_libraries(${name} PRIVATE ${CMAKE_DL_LIBS})
  if(MSVC)
    target_compile_options(${name} PRIVATE /utf-8 /EHsc /W4 /permissive-)
    target_compile_definitions(${name} PRIVATE _CRT_SECURE_NO_WARNINGS)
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

# ---- shared: the two programs, and the card's SPIR-V modules from the shared make_modules.py
tc_executable(vkprobe "" vkprobe.cpp)
tc_executable(tc_gemm "" tc_gemm.cpp)
tc_python_step(modules ${CMAKE_SOURCE_DIR}/make_modules.py ${GPU_VARIANT_USED})
add_dependencies(tc_gemm modules)

# ---- anything only this card's folder has
if(EXISTS ${VARIANT_DIR}/CMakeLists.txt)
  add_subdirectory(${VARIANT_DIR} ${CMAKE_BINARY_DIR}/${GPU_VARIANT_USED})
endif()
