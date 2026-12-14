# sm_120 tensor cores through Vulkan

Hand-written SPIR-V kernels that run fp8 and fp16 matrix products on the tensor cores of NVIDIA's consumer Blackwell GPUs (sm_120) through
`VK_KHR_cooperative_matrix`, with a runner that checks the results and measures the rate. Run `bash run.sh` on Linux or `.\run.cmd` on Windows.

These are ordinary Khronos extensions exposed by the NVIDIA driver; no restriction is bypassed. The project enables and uses them, and shows what they deliver.

## Status and disclaimer

- Research code. Hardware results below were measured on Windows 11 with a GeForce RTX 5060 Ti 16 GB and a GeForce RTX 5070 12 GB. Linux GPU performance is unverified.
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

## Requirements and quickstart

Both platforms use CMake 3.20+, C++17 and Python 3 (standard library only). The runner needs an NVIDIA Vulkan 1.3+ driver with
`VK_KHR_cooperative_matrix`, `VK_EXT_shader_float8` and the matrix shapes shown by `vkprobe`. The project bundles the headers and loads Vulkan
at runtime. You can build without the Vulkan SDK or CUDA toolkit.

### Linux

Install your distribution's NVIDIA driver with Vulkan support. You also need Bash, a C++17 compiler such as GCC or Clang, Make or Ninja,
CMake, Python 3 and the Vulkan loader (`libvulkan.so.1`). For example, on Debian or Ubuntu with the driver already installed, run

```bash
sudo apt install build-essential cmake python3 libvulkan1
```

From the project directory, run

```bash
bash run.sh probe     # optional, lists devices and matrix support without running kernels
bash run.sh           # detect the GPU, build, check five kernels and print their rates
```

You can also use `./run.sh` when the executable bit is set. The benchmark works without a desktop or `nvidia-smi`.
The launcher puts CMake files under `build/cmake-linux/` and programs and shaders
under `build/<profile>/`. Use `bash run.sh --help` for the command list. You can also call the binaries directly after a build.

```bash
bash run.sh build
bash run.sh check fp8 256 256 1024
bash run.sh rate f16_w128x64x64e 16384 2048 2048 20
bash run.sh stats fp8_w128x64x128e
TC_DEVICE=1 bash run.sh                  # Vulkan index from the probe, on a multi-GPU machine
GPU_VARIANT=5060-16gb bash run.sh build  # force a build profile, even without a GPU
```

The `5070-12gb` profile includes additional tools. The physics benchmark runs headless by default. Install the SDL2 development package
(`libsdl2-dev` on Debian/Ubuntu) and rerun the launcher to enable the window and BMP snapshots.

```bash
bash run.sh proof quick                        # quick verification of the fastest FP8 kernel
bash run.sh proof                              # verification suite, scaling and sustained load
bash run.sh live fp8_w128x64x128e 20 500       # nvidia-smi samples during sustained load
bash run.sh physics bench 2048 512             # compare the FP32 and FP16 wave simulations
bash run.sh physics window                     # Space pauses, R restarts, Esc exits
bash run.sh physics shot waves.bmp 2048 45
```

`proof` and `live` need host-visible device-local memory. The Linux live view prints every GPU because Vulkan and `nvidia-smi` can number them
differently. The Linux window shows the FP32 tank on the left, the FP16 tank on the right, and the step counts and speedup in the title.

### Windows

Use Windows 11 and Visual Studio 2022 (or Build Tools) with the "Desktop development with C++" workload, including CMake. The runner loads `vulkan-1.dll`.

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

### GPU selection on both platforms

`vkprobe` selects the first Vulkan device with the required extensions and FP8 and FP16 shapes, or the Vulkan index specified by `TC_DEVICE`.
CMake matches that device's name against "RTX 5060" and "RTX 5070" to choose `5060-16gb` or `5070-12gb`. Both profiles use the same five default kernels.
The name match also covers untested variants such as the 5070 Ti. Other cards such as the 5080 and 5090 require an explicit profile to try the code.
`GPU_VARIANT` overrides the build profile only. Hardware checks still apply when running.

## Repository layout

| Path | What |
|---|---|
| `run.cmd` | Entry point: finds Visual Studio, detects the card, builds, runs that folder's road |
| `run.sh` | Linux launcher for detection, builds, checks, rates, statistics and the 5070 demos |
| `CMakeLists.txt` | Detection and build for both cards |
| `tc_gemm.cpp` | Runner: `check`, `rate`, `stats` |
| `vkprobe.cpp` | Cooperative-matrix table probe |
| `make_modules.py` | Emits the SPIR-V modules |
| `spirv/` | SPIR-V writer/disassembler and the kernel emitters |
| `third_party/` | Khronos Vulkan and SPIR-V headers, with their upstream licenses |
| `5060-16gb/` | RTX 5060 Ti: its road (`run.cmd`) and results README |
| `5070-12gb/` | RTX 5070: its road, the verification demo, the live view, the physics exercise, results README |
| `docs/` | How it works; tile sweep |
| `LICENSE` | Project license. The bundled headers carry their own licenses under `third_party/`. |

Everything is built under `build/`, which Git ignores. Each profile contains the programs, `bin/*.spv` and `dis/*.txt`. CMake uses `build/cmake/`
on Windows, `build/cmake-linux/` on Linux and `build/probe-linux/` for the standalone Linux probe.

## Extras for the 5070

See [5070-12gb/README.md](5070-12gb/README.md).

- `5070-12gb\proof.cmd`: verification demo. Checks every output at the timed size, poisons the output before each launch, deliberately sabotages the product to show the checker
  notices, samples `nvidia-smi` during a sustained load, and compares the rate with what the shader cores could reach.
- `live.cmd [kernel] [seconds] [refresh_ms]` (root dispatcher, runs the detected card's folder; fails on a 5060): a live `nvidia-smi` dashboard while a kernel runs (defaults: `fp8_w128x64x128e`, 20 s, 500 ms).
- `physics.cmd [bench]`: one wave simulation, side by side on the shader cores and on the tensor cores. [Details](5070-12gb/physics_exercise/README.md).

![the physics exercise window](5070-12gb/physics_exercise/screenshot.png)

## Troubleshooting

- On Linux, use `bash run.sh probe` first. If Vulkan cannot load, check that `libvulkan.so.1` is installed. If only a software device or integrated GPU appears, check the NVIDIA Vulkan driver and GPU access in your session or container.
- If `probe` lists a device but the runner rejects it, inspect the extension and matrix rows printed for that device. Even the FP16 commands currently require FP8 support.
- To build on a Linux machine without GPU access, run `GPU_VARIANT=5070-12gb bash run.sh build` or use `5060-16gb`.
- `Visual Studio 2022 ... was not found`: install the VS 2022 Build Tools with the C++ workload. The script locates it with `vswhere`.
- `CMake configure failed`: the output of the failed configure is printed and kept in `build\cmake.log`.
- `vkprobe could not reach a Vulkan device`: install or update the NVIDIA driver.
- `no supported GPU found` means the probe could not select a compatible RTX 5060 or RTX 5070. Check `TC_DEVICE` or set `GPU_VARIANT` to try another card.
- The runner stops with a message about the cooperative-matrix table or a missing extension: the driver does not expose `VK_KHR_cooperative_matrix` or the fp8 shape. Update the driver.
- `python` opens the Microsoft Store: install Python 3 from python.org or the Store, with the `py` launcher, and run again.
- `proof.exe` needs a device-local host-visible memory type (resizable BAR) and `nvidia-smi`.
- Rates differ between runs: clocks and temperature move them. Compare kernels within one run.

## Authors

Written by Chris D. Kammer and Henry Shafer.

## License

The project uses the [MIT license](LICENSE). The bundled [SPIR-V headers](third_party/SPIRV-Headers/LICENSE) and
[Vulkan headers](third_party/Vulkan-Headers/LICENSE.md) retain their upstream licenses.
