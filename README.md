# sm_120 tensor cores, unlocked through Vulkan

Switches on the tensor cores of NVIDIA's consumer Blackwell cards (sm_120) for fp8 and fp16 matrix products, through our own SPIR-V and
`VK_KHR_cooperative_matrix`, and proves they ran. One command builds and runs the right version for whichever card is in the machine:

```
run.cmd            detects the GPU, builds that card's folder with CMake, runs its kernel checks and rates
run.cmd build      build only
```

You do not need to know which card you have. `run.cmd` configures CMake, which compiles and runs `vkprobe.cpp` to read the card's name from the
Vulkan loader, and picks the folder:

| Card | Folder | What is in it |
|---|---|---|
| RTX 5060 Ti (16 GB) | `5060-16gb/` | the version that works on the 5060 Ti: its modules and its road (`run.cmd`) and the original write-up (README) |
| RTX 5070 (12 GB) | `5070-12gb/` | the version tuned for the 5070: the same, plus the proof demo (`proof.cmd`, `live.cmd`) and the physics exercise (`physics_exercise\run_physics.cmd`) |

To pick a folder without detection (say, a card the probe does not recognise yet), set `GPU_VARIANT=5060-16gb` (or `5070-12gb`) before `run.cmd`.

## What is shared

Only code that is byte-identical in both folders lives at the root:

| Root | What |
|---|---|
| `tc_gemm.cpp`, `vkprobe.cpp` | the two programs: the check/rate runner and the cooperative-matrix probe |
| `spirv/` | our SPIR-V emitters and disassembler |
| `third_party/` | the Khronos Vulkan and SPIR-V headers (with their licenses) |
| `CMakeLists.txt` | detects the card, builds the shared programs and the chosen folder's extras |

Each folder keeps what differs: `make_modules.py` (which modules to emit), `run.cmd` (its road), its README, and anything card-specific.

## Build outputs

Everything is written under `build\<folder>\` at the root (the programs, `bin\*.spv`, `dis\*.txt`, logs); `build\cmake\` holds CMake's own files.
Git ignores `build\`; delete it for a clean build.

Needs: Windows 11, an NVIDIA driver with Vulkan 1.3+ (`VK_KHR_cooperative_matrix`, `VK_EXT_shader_float8`), Visual Studio 2022 Build Tools with the
C++ and CMake components, Python 3. No Vulkan SDK, no CUDA. From PowerShell type `.\run.cmd`.
