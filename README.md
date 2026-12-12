# sm_120 tensor cores through Vulkan

Hand-written SPIR-V kernels that run fp8 and fp16 matrix products on the tensor cores of NVIDIA's consumer Blackwell GPUs (sm_120) through
`VK_KHR_cooperative_matrix`, with a runner that checks the results and measures the rate. One command builds and runs it for the card in the machine.

These are ordinary Khronos extensions exposed by the NVIDIA driver; no restriction is bypassed. The project enables and uses them, and shows what they deliver.

## Status and disclaimer

- Research code. Tested only on a GeForce RTX 5060 Ti 16 GB and a GeForce RTX 5070 12 GB, on Windows 11, with one driver version each.
- No warranty (see [LICENSE](LICENSE)). Results are measured on one machine each and vary with driver, clocks and temperature.
- Independent project. Not affiliated with, endorsed by or sponsored by NVIDIA or the Khronos Group.
- NVIDIA, GeForce, RTX, Blackwell and CUDA are trademarks of NVIDIA Corporation. Vulkan and SPIR-V are trademarks of the Khronos Group Inc. They are used for
  identification only.

## Results at a glance

Measured on one machine per card; your numbers will differ. Correctness checks (integer dataset bit-identical to the host; random dataset inside a stated tolerance) pass
for every kernel listed. The rates indicate tensor-core use; they are not a hardware counter. Details, methods and caveats are in the folder READMEs.

**RTX 5060 Ti 16 GB**, one run of `run.cmd`, 16384 x 2048 x 2048 matrix product with f32 output, best of 20 launches ([5060-16gb/README.md](5060-16gb/README.md)):

| kernel | TFLOP/s (best) | median |
|---|---|---|
| fp8, 128 x 64 tile | 124.3 | 116.8 |
| fp16, 128 x 64 tile | 68.2 | 67.7 |
| fp8, 128 x 128 tile | 107.3 | 104.0 |
| fp16, f16 slab accumulation, 128 x 128 tile | 58.1 | 53.9 |
| fp16, f32 accumulation | 38.3 | 36.4 |

**RTX 5070 12 GB**, a wave simulation whose time step is eight dense matrix products, FP32 shader cores against the fp16 tensor-core kernel, N = 2048, GPU
timestamps ([5070-12gb/physics_exercise/README.md](5070-12gb/physics_exercise/README.md)):

| | FP32 baseline | tensor cores | ratio |
|---|---|---|---|
| product kernel alone | 12.4 TFLOP/s | 95.3 TFLOP/s | 7.7x |
| whole time step | 76.6 steps/s | 517.4 steps/s | 6.8x |

The 5070's own GEMM table is not published here: `run.cmd` prints it for your card.

## How it works

1. `make_modules.py` emits SPIR-V modules with a small Python SPIR-V writer (`spirv/`). No glslang or Vulkan SDK is used.
2. The runner (`tc_gemm.cpp`) creates a Vulkan device with `VK_KHR_cooperative_matrix` and `VK_EXT_shader_float8` and the matching feature bits turned on.
3. The kernels issue `OpCooperativeMatrixMulAddKHR` on the shapes in the device's cooperative-matrix table (16x16x32 fp8, 16x16x16 fp16). The driver lowers that opcode to the
   tensor-core instruction.
4. Each kernel is checked: an integer dataset whose every partial sum is exact must match the host bit for bit; a random dataset must stay inside a tolerance.
5. The rate is measured on device-local buffers after warm-up launches (best and median).
6. `vkprobe.cpp` prints the card's cooperative-matrix table; the runner stops with a message if the fp8 shape is missing.

More in [docs/how-it-works.md](docs/how-it-works.md); the tile experiments behind the shipped kernels in [docs/tile-sweep.md](docs/tile-sweep.md).

## Requirements

- Windows 11
- An NVIDIA driver with Vulkan 1.3+ that exposes `VK_KHR_cooperative_matrix` and `VK_EXT_shader_float8`
- Visual Studio 2022 (or Build Tools) with the "Desktop development with C++" workload (CMake is included)
- Python 3 (standard library only)

No Vulkan SDK and no CUDA toolkit are needed; the runner loads the `vulkan-1.dll` that Windows ships.

## Quickstart

```
git clone <repository URL>
cd sm_120_tensor_cores_unlock
run.cmd
```

From PowerShell use `.\run.cmd`. `run.cmd` finds Visual Studio, configures CMake, builds a small probe to read the GPU's name and picks the matching folder, builds it, then runs
its road: the cooperative-matrix table, a correctness check of each kernel, and a rate for each. It prints the folder it chose (`[run] GPU folder: ...`).
Expected shape of the output (numbers differ per card):

```
[tc_gemm] NVIDIA GeForce RTX ..., Vulkan 1.4.xxx, driver 0x...
[tc_gemm] cooperative-matrix table: 15 entries; 16x16x32 fp8-e4m3 -> f16: present; -> f32: present
[check] fp8_w128x64x128e int  M=256 N=256 K=1024: ... BIT-IDENTICAL; ...
[check] fp8_w128x64x128e rand M=256 N=256 K=1024: ... within the tolerance; ...
[check] fp8_w128x64x128e PASS: the product ran on the tensor cores ...
...
[rate] fp8_w128x64x128e M=16384 N=2048 K=2048 f32 out: best ... ms = ... TFLOP/s, median ... ms = ... TFLOP/s (20 timed launches after 5 warm-ups, ...)
```

Other commands:

```
run.cmd build                      build only
set GPU_VARIANT=5070-12gb          (cmd; PowerShell: $env:GPU_VARIANT = '5070-12gb') force a folder: 5060-16gb or 5070-12gb
```

When `GPU_VARIANT` is set, `run.cmd` prints both the forced folder and what it detected.

Other sm_120 cards (5070 Ti, 5080, 5090, 5060 8 GB, ...) have not been tested. Detection reads the device name and looks for "RTX 5060" or "RTX 5070"; a card that matches neither stops with a
message listing the devices it saw, and a name that does match one of them (for example a 5070 Ti) gets that folder without having been tested. On a machine with more than one GPU,
the `tc_*` tools use the first device that offers the fp8 cooperative-matrix shape; the environment variable `TC_DEVICE` selects one explicitly.

## Repository layout

| Path | What |
|---|---|
| `run.cmd` | Entry point: finds Visual Studio, detects the card, builds, runs that folder's road |
| `CMakeLists.txt` | Detection and build for both cards |
| `tc_gemm.cpp` | Runner: `check`, `rate`, `stats` |
| `vkprobe.cpp` | Cooperative-matrix table probe |
| `make_modules.py` | Emits the SPIR-V modules |
| `spirv/` | SPIR-V writer/disassembler and the kernel emitters |
| `third_party/` | Khronos Vulkan and SPIR-V headers, with their upstream licenses |
| `5060-16gb/` | RTX 5060 Ti: its road (`run.cmd`) and results README |
| `5070-12gb/` | RTX 5070: its road, the verification demo, the live view, the physics exercise, results README |
| `docs/` | How it works; tile sweep |
| `LICENSE`, `THIRD_PARTY_NOTICES.md` | License and third-party notices |

Everything is built into `build\<folder>\` (programs, `bin\*.spv`, `dis\*.txt`, logs); `build\cmake\` holds CMake's files. `build\` is ignored by git; delete it for a clean build.

## Extras for the 5070

See [5070-12gb/README.md](5070-12gb/README.md).

- `5070-12gb\proof.cmd`: verification demo. Checks every output at the timed size, poisons the output before each launch, deliberately sabotages the product to show the checker
  notices, samples `nvidia-smi` during a sustained load, and compares the rate with what the shader cores could reach.
- `live.cmd [kernel] [seconds] [refresh_ms]` (root dispatcher, runs the detected card's folder; fails on a 5060): a live `nvidia-smi` dashboard while a kernel runs (defaults: `fp8_w128x64x128e`, 20 s, 500 ms).
- `physics.cmd [bench]`: one wave simulation, side by side on the shader cores and on the tensor cores. [Details](5070-12gb/physics_exercise/README.md).

![the physics exercise window](5070-12gb/physics_exercise/screenshot.png)

## Troubleshooting

- `Visual Studio 2022 ... was not found`: install the VS 2022 Build Tools with the C++ workload. The script locates it with `vswhere`.
- `CMake configure failed`: the output of the failed configure is printed and kept in `build\cmake.log`.
- `vkprobe could not reach a Vulkan device`: install or update the NVIDIA driver.
- `no supported GPU found`: the probe saw no RTX 5060 or RTX 5070. Set `GPU_VARIANT` to try a folder anyway.
- The runner stops with a message about the cooperative-matrix table or a missing extension: the driver does not expose `VK_KHR_cooperative_matrix` or the fp8 shape. Update the driver.
- `python` opens the Microsoft Store: install Python 3 from python.org or the Store, with the `py` launcher, and run again.
- `proof.exe` needs a device-local host-visible memory type (resizable BAR) and `nvidia-smi`.
- Rates differ between runs: clocks and temperature move them. Compare kernels within one run.

## Authors

Written by Chris D. Kammer and Henry Shafer.

## License

MIT; see [LICENSE](LICENSE). Third-party components under `third_party/` keep their upstream licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
