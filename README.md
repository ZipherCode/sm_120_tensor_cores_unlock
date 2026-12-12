# The tensor-core path, standalone (2026-12-10)

## Building

Every build output goes under `build\` at the repository root; nothing is written next to the sources. Git ignores `build\`, and deleting it
gives a clean build. From PowerShell, type the scripts with `.\` in front (`.\build.cmd`).

```
build.cmd                          MSVC builds build\vkprobe.exe and build\tc_gemm.exe (edit the vcvars64 path at the top if yours differs)
run.cmd                            python make_modules.py writes build\bin\*.spv and build\dis\*.txt, then vkprobe, then check and rate each kernel
proof.cmd, live.cmd                build\demo\proof.exe (demo\build_proof.cmd); proof.cmd's log is build\demo\proof_log.txt
physics_exercise\run_physics.cmd   build\physics_exercise\: physics.exe, its modules in bin\ and dis\, physics_log.txt
```

Each program finds its modules relative to its own executable: `build\tc_gemm.exe` reads `build\bin\`, and `build\demo\proof.exe` and
`build\physics_exercise\physics.exe` read `..\bin\`, which is `build\bin\`.

This folder is the smallest thing that switches on the RTX 5060 Ti's (sm_120) tensor cores for a matrix product, in fp8 and in fp16, and proves they ran.
It is self-contained: build it, run it, read the numbers. Nothing in it needs the GPU operating system (the ring, jobs, windows, workers)
or the program compiler (the front end, the thread-form sections, the sm_120 machine-code back end). Those stay where they are.

The Linux form of this folder is `../tensor_core_path_linux_2026-12-10/`: the same sources with `build.sh` / `run.sh` in place of `build.cmd` / `run.cmd`.
The two `.cpp` files are the same files in both folders (one `#ifdef _WIN32` block each for the loader, the clock and the executable's folder).
The Linux folder has not been compiled on Linux here (no Linux machine); its README says exactly what was and was not run.

What it needs on the machine:
- Windows 11 with an NVIDIA driver that exposes Vulkan 1.3+ with `VK_KHR_cooperative_matrix` and `VK_EXT_shader_float8` (the 5060 Ti's
  driver does; `vkprobe.exe` tells you in one line if yours does not). The Vulkan loader is the `vulkan-1.dll` Windows ships. No Vulkan SDK.
- Visual Studio 2022 Build Tools (`cl.exe`). No CUDA toolkit, no nvcc, no glslang.
- Python 3 (3.13 here) for `make_modules.py`. No packages.

## The road, in order

```
build.cmd            cl.exe builds build\vkprobe.exe and build\tc_gemm.exe (edit the vcvars64 path at the top if yours differs)
run.cmd              1. python make_modules.py                our emitters write the seven modules into build\bin\ (+ build\dis\*.txt, our own disassembly):
                                                              tc_pack, tc_gemm_fp8, tc_gemm_f16, tc_gemm_f16_fast, tc_gemm_f16_plain,
                                                              tc_gemm_fp8_w128x64x128e, tc_gemm_f16_w128x64x64e
                     2. vkprobe.exe                           the card's cooperative-matrix table (enumeration only; nothing runs on the card)
                     3. tc_gemm.exe check fp8                 X[M x K] * W[N x K]^T + bias on the tensor cores vs the host; the integer dataset must be BIT-IDENTICAL
                        tc_gemm.exe check fp8_w128x64x128e    the same with the narrow-tile fp8 kernel, the fastest fp8 here
                        tc_gemm.exe check f16_w128x64x64e     the same with the narrow-tile fp16 kernel, the fastest fp16 here
                        tc_gemm.exe check f16_fast            the same with the 128 x 128 fast fp16 kernel (f16 slab accumulators folded into f32)
                        tc_gemm.exe check f16                 the same with the f32-accumulate fp16 kernel
                     4. tc_gemm.exe rate fp8                  the kernel on device-local buffers, TFLOP/s (default M 16384, N 2048, K 2048;
                        tc_gemm.exe rate fp8_w128x64x128e     5 warm-up launches, then 20 timed ones: the best and the median)
                        tc_gemm.exe rate f16_w128x64x64e
                        tc_gemm.exe rate f16_fast
                        tc_gemm.exe rate f16
```

Not in `run.cmd`, run by hand: `tc_gemm.exe stats fp8_w128x64x128e` prints what the driver made of a module: registers a thread, spills, shared memory
(VK_KHR_pipeline_executable_properties).

`tc_gemm.exe check f16 512 256 2048` runs a check at another size (M and N multiples of the kernel's tile, K a multiple of 128); `tc_gemm.exe rate fp8 8192 4096 4096`
likewise, and a fourth number, `rate fp8_w128x64x128e 16384 2048 2048 3000`, times that many launches instead of 20. Without a format word, fp8.
The format words: `fp8`, `fp8_w128x64x128e`, `f16_w128x64x64e`, `f16_fast`, `f16`, `f16_plain`; `stats` takes one too. For the rate use `fp8_w128x64x128e`
and `f16_w128x64x64e`, the fastest of each format on this card; `fp8` is the GPU OS's own product kernel byte for byte; `f16` is the one if every
multiply-add must be accumulated in f32.

## What is in the folder

| file | what it is | where it came from |
|---|---|---|
| `spirv/spv.py` | our SPIR-V writer and disassembler: opcodes and enumerants from the published grammar, a `Module` that assembles instruction by instruction | the GPU OS tree, `vulkan/spirv/spv.py`, verbatim |
| `spirv/gen_spirv.py` | our emitter: `build_pack()` (f32 -> fp8 e4m3) and `build_gemm()` (the fp8 cooperative-matrix GEMM). This is the whole tensor-core kernel, written as SPIR-V by hand through `spv.py` | `vulkan/spirv/gen_spirv.py`, verbatim |
| `spirv/gen_tc16.py` | our fp16 GEMMs on the same builder: `build_gemm_f16_fast()` (staged, f16 slab accumulators folded into f32: the fastest), `build_gemm_f16()` (staged, every MulAdd into f32) and `build_gemm_f16_plain()` (unstaged, the one to read first); 16 x 16 x 16 f16 tiles | new |
| `spirv/gen_tc_wide.py` | our tile-sweep emitter on the same builder: `build_gemm(fmt, BM, BN, BK, WM, WN, dbuf, epi)` emits the staged kernel for any tile (fp8 or f16; f16 slab accumulators folded into f32; register prefetch or two shared slabs; the direct or the staged coalesced epilogue). The two shipped narrow-tile kernels are `build_gemm("fp8", 128, 64, 128, 4, 2, epi="staged")` and `build_gemm("f16", 128, 64, 64, 4, 2, epi="staged")`; every other tile it emits was measured and lost (the table under "Where the rate goes") | new |
| `make_modules.py` | calls the seven builders, writes `build\bin\*.spv`, disassembles into `build\dis\*.txt`, counts the cooperative-matrix instructions | new |
| `vkprobe.cpp` | prints the device's cooperative-matrix table, the fp8 features, the queue families. Enumeration only | `vulkan/vkprobe.cpp`, verbatim but for the loader block (`#ifdef _WIN32` / `dlopen`) |
| `tc_gemm.cpp` | the runner: creates the device with the tensor-core features switched on, uploads, dispatches pack then GEMM, checks against the host, times the rate; `stats` prints the driver's statistics of a compiled module | new, modeled on `vulkan/vkrun.cpp`; the platform block (`#ifdef _WIN32`) for the loader, the clock and the executable's folder |
| `build.cmd`, `run.cmd` | the build and the road | new |
| `build/` | written by `build.cmd` (the executables) and `make_modules.py` (the seven modules in `build\bin`, their disassembly in `build\dis`). Not shipped: git ignores it, the folder is source only | |
| `third_party/Vulkan-Headers` | the Khronos Vulkan headers (`vulkan_core.h`, `vk_platform.h`, `vk_video/*`), with their LICENSE.md (Apache-2.0 OR MIT) and the full texts of both licenses in `LICENSES/` | the Khronos Group |
| `third_party/SPIRV-Headers` | the SPIR-V grammar `spirv.core.grammar.json` that `spv.py` reads, with its LICENSE (the Khronos MIT-style license) | the Khronos Group |

Two of the modules this folder emits, `tc_gemm_fp8.spv` and `tc_pack.spv`, are byte-identical to the GPU OS's gated `coder_gemm_fast4.spv` and
`coder_pack.spv` (checked 2026-12-10 with `cmp`; re-checked 22:1x against the 21:0x set after the seventh module was added), so `fp8` here is exactly
the product kernel the OS runs. The narrow-tile kernels below are faster on this card; the OS's worker still runs the 128 x 128 kernel in its product
op (moving it is one module's change there, gated like every other).

## What activates the tensor cores (three places)

**1. The device.** `tc_gemm.cpp`, `init_device()`: the device is created with the extensions `VK_KHR_cooperative_matrix` and `VK_EXT_shader_float8`
and this feature chain:

```
VkPhysicalDeviceShaderFloat8FeaturesEXT        shaderFloat8 = 1, shaderFloat8CooperativeMatrix = 1
VkPhysicalDeviceCooperativeMatrixFeaturesKHR   cooperativeMatrix = 1
VkPhysicalDeviceVulkan12Features               shaderFloat16, shaderInt8, storageBuffer8BitAccess, vulkanMemoryModel, vulkanMemoryModelDeviceScope
VkPhysicalDeviceVulkan11Features               storageBuffer16BitAccess
```

Without the first two the pipeline will not compile; without the memory-model features the module's `OpCapability VulkanMemoryModel` is refused.

**2. The module.** `spirv/gen_spirv.py`, `build_gemm()` and `emit_gemm_tile()`. The module declares

```
OpCapability CooperativeMatrixKHR   OpCapability Float8CooperativeMatrixEXT   OpCapability Float8EXT   OpCapability Float16   OpCapability VulkanMemoryModel
OpExtension "SPV_KHR_cooperative_matrix"   OpExtension "SPV_EXT_float8"
```

and uses four cooperative-matrix types: A = fp8 16 x 32 (`MatrixA`), B = fp8 32 x 16 (`MatrixB`), an f16 16 x 16 accumulator and an f32 16 x 16 accumulator.
One workgroup of 256 threads (8 subgroups of 32) owns a 128 x 128 output tile; each subgroup owns 2 x 4 accumulator tiles (32 rows x 64 columns).
Per slab of 128 of K: the slab of A and of W is staged in shared memory (padded rows, 144 bytes), then for each of the 4 k-steps of 32 the subgroup
loads its A and B pieces with `OpCooperativeMatrixLoadKHR` and issues `OpCooperativeMatrixMulAddKHR` into the f16 accumulators (32 of them in the
module: 8 tiles x 4 k-steps); at the slab's end the f16 block sums are converted and added into the f32 accumulators. The driver lowers each
`OpCooperativeMatrixMulAddKHR` on the 16 x 16 x 32 fp8 shape to the card's tensor-core instruction. That one opcode is the tensor-core path;
everything else in the module is addressing, staging and the epilogue.

The fp16 kernel (`spirv/gen_tc16.py`, `build_gemm_f16()`) is the same path with the f16 shape: A = f16 16 x 16, B = f16 16 x 16, an f32 16 x 16
accumulator, `OpCooperativeMatrixMulAddKHR` on 16 x 16 x 16, accumulating straight into f32. Its loop is the fp8 kernel's: per slab of 64 of K the
128 x 64 pieces of A and of W are staged in shared memory (256 threads x 4 uvec4 each per matrix, padded rows of 144 bytes, 36,864 bytes in all), the
next slab's pieces are prefetched into registers while this slab is multiplied (4 k-steps of 16, each 2 + 4 tile loads and 8 MulAdds per subgroup,
32 MulAdds in the module), with a workgroup barrier around the swap. The epilogue is simpler than the fp8 one: the bias enters as a 16 x 16 matrix
loaded from the bias row with a row stride of 0, `out = acc * os + bias` by `OpMatrixTimesScalar` and `OpFAdd` on the matrices, stored row-major with
`OpCooperativeMatrixStoreKHR`. Capabilities: `CooperativeMatrixKHR`, `Float16`, `GroupNonUniform`, `VulkanMemoryModel`.

**The fast fp16 kernel** (`build_gemm_f16_fast()`, `tc_gemm_f16_fast.spv`) is that loop with the fp8 kernel's accumulation. On this card the tensor
cores run fp16 at twice the rate when the accumulator is f16 rather than f32 (on GeForce cards NVIDIA halves the f32-accumulate rate), so the 4
k-steps of each 64-deep slab accumulate into 8 f16 matrices (the table row `16x16 x16 f16 f16 f16 f16`), and at the slab's end each is converted
(`OpFConvert`) and added (`OpFAdd`) into the f32 accumulators. The integer dataset stays exact: every slab sum is an integer below 2,048, which f16
holds exactly. The random dataset carries one f16 rounding per slab sum: measured 0.040 % of max |ref| at K 1,024 and 0.038 % at K 2,048, against
the fp8 kernel's tolerance of 4 % / 0.5 %. A two-slab block (128 of K, the fp8 kernel's own) was measured slower, 47.2 against 57.7 TFLOP/s, and
less exact (0.055 %), so the block is one slab. 174 registers a thread, 36,864 bytes of shared memory, the staged kernel's capabilities.

**The narrow-tile kernels** (`spirv/gen_tc_wide.py`; `tc_gemm_fp8_w128x64x128e.spv`, `tc_gemm_f16_w128x64x64e.spv`) are the fastest of each format on
this card. They are the same staged loop with f16 slab accumulators folded into f32, on a 128 x 64 output tile: the 8 subgroups as 4 x 2, each owning
32 rows x 32 columns = 2 x 2 accumulator tiles (4 f16 and 4 f32 a subgroup instead of 8 and 8); a slab of 128 of K for fp8 (4 k-steps of 32) and of 64
for fp16 (4 k-steps of 16); 27,648 bytes of shared memory (padded rows of 144 bytes). The halved accumulator set brings the kernel to 113 registers a
thread (`stats`), so an SM's 65,536 registers hold TWO workgroups of 256 threads, and the second one's multiply-adds run through the first one's
barriers, slab loads and epilogue. The epilogue is the fp8 kernel's staged one: each subgroup stores its tiles into its own 2 KB region of the A slab's
shared memory with `OpCooperativeMatrixStoreKHR` (two tiles side by side, stride 8 uvec4), a subgroup barrier, then every lane reads back 4 uvec4,
scales, adds the bias and stores 16-byte vec4 words row-major into the output: a coalesced write of the 128 MB of f32 instead of the matrix store's
scattered one, worth 3 to 6 % in the sweep. Dispatch `(N / 64, M / 128, 1)`; M a multiple of 128, N of 64, K of 128. The bindings and push constants
of the fp16 kernels (mode 1, f32 out); for fp8 the operands are the pack's e4m3 bytes, as for `fp8`. Checks: the integer dataset BIT-IDENTICAL for
both; the random dataset 0.037 % / 0.0076 % (fp8) and 0.040 % / 0.0061 % (fp16) of max |ref| against the 4 % / 0.5 % tolerance, to the digit the
figures of `fp8` and `f16_fast`: the same slab depth gives the same slab sums in the same order. Capabilities as the staged kernels.

`build_gemm_f16_plain()` in the same file is the kernel to read first: the same product with no staging at all, every A and B tile loaded straight
from the buffer (A row-major with stride K, B column-major out of W with stride K), one loop over K in steps of 16. Same result, a lower rate.
`tc_gemm.exe check f16_plain` and `rate f16_plain` run it.

**3. The shape.** The driver only accepts shapes in the device's cooperative-matrix table. `vkprobe.exe` prints it; on the 5060 Ti (driver 0x93d58000,
Vulkan 1.4.325) it has 15 entries, the four fp8 rows being

```
16x16 x16   f16      f16      f16 f16   subgroup     <- the fast fp16 and f16_w128x64x64e kernels' slab accumulator
16x16 x16   f16      f16      f32 f32   subgroup     <- the f16 and f16_plain kernels
16x16 x32   fp8-e5m2 fp8-e5m2 f16 f16   subgroup
16x16 x32   fp8-e5m2 fp8-e5m2 f32 f32   subgroup
16x16 x32   fp8-e4m3 fp8-e4m3 f16 f16   subgroup     <- the fp8 and fp8_w128x64x128e kernels' block accumulator
16x16 x32   fp8-e4m3 fp8-e4m3 f32 f32   subgroup
```

`tc_gemm.exe` checks the e4m3 -> f16 row is present before it builds a pipeline and stops with a message if it is not (the f16 row is on every
NVIDIA card that has cooperative matrices at all).

## The modules' interfaces

`tc_pack.spv`: 256 threads a workgroup, one element each. Push constants `{u32 M, u32 F, u32 Kpad, f32 inv}`. Binding 0 = X (f32, M rows of F,
row stride F), binding 1 = O (fp8, M rows of Kpad). Element i -> row i / Kpad, column i % Kpad; columns past F are written as 0 (the K padding).
Value: `clamp(x * inv, -448, 448)` converted to e4m3. Dispatch `((M * Kpad + 255) / 256, 1, 1)`.

`tc_gemm_fp8.spv`: 256 threads a workgroup, one 128 x 128 tile. Push constants `{u32 M, u32 N, u32 K, u32 mode, f32 os, f32 inv_next, u32 fmamode (unused), u32 amax_word}`.
Bindings: 0 = A (fp8, M x K row-major), 1 = W (fp8, N x K row-major: the weight matrix stored transposed, so the product is A W^T),
2 = bias (f32, N), 3 = fp8 output (mode 0), 4 = f32 output (mode 1, M x N row-major), 5 = u32 words (mode 0 writes the row block's amax there).
Dispatch `(N / 128, M / 128, 1)`: workgroup x is the column tile, y the row tile. M, N, K multiples of 128.
Epilogue: `v = fma(acc, os, bias[col])`; mode 1 stores v as f32; mode 0 stores `clamp(relu(v) * inv_next, -448, 448)` as fp8 and atomically maxes
`relu(v)` into word `amax_word` of binding 5 (the next layer's delayed scale). Unused bindings may be bound to any small buffer.

`tc_gemm_f16_fast.spv`, `tc_gemm_f16.spv` and `tc_gemm_f16_plain.spv`: the same bindings and push constants, with A (M x K) and W (N x K) in f16 row-major; bindings 3 and 5 are not declared; only
N, K and os are read; mode 1 (f32 out) only: `out = (A W^T) * os + bias`. There is no f16 pack stage: the caller supplies f16 (tc_gemm.cpp converts
on the host with round-to-nearest-even). Dispatch `(N / 128, M / 128, 1)`, M, N, K multiples of 128.

`tc_gemm_fp8_w128x64x128e.spv` and `tc_gemm_f16_w128x64x64e.spv`: the fp16 kernels' bindings and push constants (0 = A, 1 = W, 2 = bias, 4 = f32
output; only N, K and os are read; mode 1 only), A (M x K) and W (N x K) row-major in fp8 e4m3 (after the pack) or in f16. Dispatch `(N / 64, M / 128, 1)`;
M a multiple of 128, N of 64, K of 128.

## How the check proves the product ran on the tensor cores

The integer dataset: X holds integers in -2..2, W holds the e4m3 codes of integers in -2..2, bias integers in -2..2. Every product and every partial
sum is an integer below 2,048, so the f16 block accumulation is exact and the f32 sums are exact: the device's output must be bit-identical to the host's.
A product that did not run, ran the wrong shape, or addressed the tiles wrongly cannot pass. The random dataset (fp8 values with exponents 3..10,
X uniform in [-4, 4] packed by the device) is reported against the host's f64 sums with the f16 block tolerance (4 % of max |ref| for the largest
error, 0.5 % for the mean); the host reference decodes the very fp8 bytes the device holds (X as the pack wrote them), so only the summation order differs.

For the fp16 kernels the same two datasets run on f16 operands the host rounds itself. In `f16` and `f16_plain` the accumulation is f32, so the integer
dataset is again exact (bit-identical required) and the random one is held to 0.1 % of max |ref| for the largest error and 0.01 % for the mean. In
`f16_fast` the slab sums are f16: the integer dataset is still exact (bit-identical required) and the random one is held to the fp8 kernel's 4 % / 0.5 %.
The two narrow-tile kernels have f16 slab sums as `f16_fast` has, so both are held the same way: bit-identical on the integer dataset, 4 % / 0.5 % on the random one.

## Results on the 5060 Ti

- 2026-12-10 15:11: build OK (both executables); the modules emitted and byte-identical to the gated ones; `vkprobe.exe` as printed above.
- 2026-12-10 17:1x-19:4x: the fp16 kernels added (`gen_tc16.py`: the staged one, 32 MulAdd, and the plain one, 8 MulAdd); emitted and built; the fp8 module unchanged.
- 2026-12-10 20:31, the card free, driver 0x93d58000, Vulkan 1.4.325, every kernel built from this folder's sources (re-checked 20:39 from the portable
  `tc_gemm.cpp` / `vkprobe.cpp` as they are here: the three checks PASS again, the numbers below unchanged):

| kernel | check, integer dataset (256 x 256 x 1024) | check, random dataset | rate (16384 x 2048 x 2048, f32 out, best of 3) |
|---|---|---|---|
| fp8 (`tc_gemm_fp8.spv`, after the pack) | BIT-IDENTICAL to the host | max err 0.037 % of max ref, mean 0.0076 % (tolerance 4 % / 0.5 %) | 1.318 ms = **104.2 TFLOP/s** |
| fp16 fast (`tc_gemm_f16_fast.spv`), 21:0x | BIT-IDENTICAL (also at 512 x 512 x 2048) | max err 0.040 %, mean 0.0061 % (tolerance 4 % / 0.5 %) | 2.383 ms = **57.7 TFLOP/s** (61.1 at K 4096) |
| fp16 f32-accumulate (`tc_gemm_f16.spv`) | BIT-IDENTICAL | max err 0.000 %, mean 0.0000 % (tolerance 0.1 % / 0.01 %) | 3.615 ms = **38.0 TFLOP/s** |
| fp16 plain (`tc_gemm_f16_plain.spv`) | BIT-IDENTICAL | the same values as the staged one | 8.229 ms = 16.7 TFLOP/s |

  All PASS. The rates are host-timed from submit to fence, so they include the launch overhead; the driver's pipeline compiles took 35 to 88 ms each.
  The fp8 rate is 1.8 x the fast fp16 one and 2.7 x the f32-accumulate one: on these tensor cores fp8 is twice the fp16 rate to begin with, and
  f32 accumulation halves the fp16 rate again. Where the rest goes: the next section.
- 2026-12-10 21:0x: the fast fp16 kernel built, checked and rated (its row above); the `stats` command added; the fp8, f16 and f16_plain modules
  byte-identical to the 20:31 ones (`cmp`), so their rows stand.
- 2026-12-10 21:4x-22:1x: the tile sweep (the next section) and the two narrow-tile kernels it found, shipped; `rate` changed from the best of 3
  launches to 5 warm-up launches and 20 timed ones (the best and the median printed; a fourth number sets the count). The whole road run from a
  fresh copy of this folder at 22:1x (`run.cmd`, exit 0): the seven modules emitted, the five older ones byte-identical to the 21:0x set, the
  five checks PASS, and in that one run (16384 x 2048 x 2048, f32 out):

| kernel | check, integer dataset | check, random dataset | rate, best of 20 | median of 20 |
|---|---|---|---|---|
| `fp8_w128x64x128e` (`tc_gemm_fp8_w128x64x128e.spv`) | BIT-IDENTICAL | 0.037 % / 0.0076 % | 1.106 ms = **124.3 TFLOP/s** | 1.177 ms = 116.8 |
| `f16_w128x64x64e` (`tc_gemm_f16_w128x64x64e.spv`) | BIT-IDENTICAL | 0.040 % / 0.0061 % | 2.014 ms = **68.2 TFLOP/s** | 2.030 ms = 67.7 |
| `fp8` (the OS's kernel) | BIT-IDENTICAL | 0.037 % / 0.0076 % | 1.281 ms = 107.3 | 1.322 ms = 104.0 |
| `f16_fast` | BIT-IDENTICAL | 0.040 % / 0.0061 % | 2.364 ms = 58.1 | 2.550 ms = 53.9 |
| `f16` | BIT-IDENTICAL | 0.000 % / 0.0000 % | 3.591 ms = 38.3 | 3.777 ms = 36.4 |

  Sustained, at 22:0x: `rate fp8_w128x64x128e 16384 2048 2048 3000` (3,000 timed launches) best 1.097 ms = 125.3 TFLOP/s, median 1.130 ms = 121.6;
  `rate fp8` over 1,500 launches best 108.1, median 106.5. Inside one run the narrow kernels are 16 % (fp8) and 17 % (fp16) over the 128 x 128 ones.
  A rate still moves with the card's clock between runs (on 2026-12-10 the 128 x 128 fp8 kernel read 88 to 108 TFLOP/s across runs), so compare
  kernels inside one run and read a single number as that run's, not the kernel's.

## Where the rate goes (measured 2026-12-10 21:0x-22:1x, the same card and driver)

**`tc_gemm.exe stats`** (the driver's figures): registers a thread `fp8` 176, `f16_fast` 174, `f16` 142, `f16_plain` 122, the two narrow-tile
kernels 113; shared memory 36,864 B for the 128 x 128 staged kernels, 27,648 B for the narrow ones; stack 0 everywhere (no spills). The "Local
Memory Size" the driver reports is 2^36 for every module, the 16-register pack kernel included, so it carries no information here. An SM holds
65,536 registers: at 142 or more a thread it holds ONE workgroup of 256 threads; at 113 it holds TWO.

**The tile sweep** that found the narrow kernels (`spirv/gen_tc_wide.py`; every form checked first on the integer dataset, all BIT-IDENTICAL;
then rated at 16384 x 2048 x 2048, f32 out; TFLOP/s, the warmed median inside one session unless marked "best of 3", the earlier timing; fp8 slabs
128 deep and f16 slabs 64 deep unless marked; the subgroups 4 x 2 across the tile unless marked; the direct matrix-store epilogue unless marked
"staged"; "workgroups an SM" is what the 65,536-register file holds at the measured register count):

| tile M x N (x K slab) | registers | workgroups an SM | fp8 | fp16 (f16 slab sums) |
|---|---|---|---|---|
| 128 x 128, the shipped `fp8` / `f16_fast` (staged epilogue; `gen_spirv` / `gen_tc16`) | 176 / 174 | 1 | 106.8 | 58.0 |
| 128 x 128, `gen_tc_wide`'s form | | 1 | 92.5 (best of 3) | |
| 256 x 128 (x 64 / x 32) | 255 | 1 | 98.2 | 53.4 |
| 256 x 128, the subgroups 8 x 1 | 255 | 1 | 91.4 (best of 3) | |
| 128 x 256 | 255 | 1 | 59.9 | 52.1 |
| 128 x 128, two shared slabs (x 64 / x 32), one barrier a slab | 135 | 1 | 55.4 | 28.8 |
| 128 x 64, two shared slabs (x 64 / x 32), one barrier a slab | 79 | 3 | 89.0 | 47.6 |
| 128 x 64 | 109 | 2 | 117.9 | 66.1 |
| 64 x 128 | | 2 | 117.7 | 65.7 |
| 128 x 64, the subgroups 8 x 1 | 111 | 2 | 114.3 | 63.9 |
| 64 x 64 | 66 | 3 | 104.2 | 53.8 |
| **128 x 64, staged epilogue: the shipped `fp8_w128x64x128e` / `f16_w128x64x64e`** | 113 | 2 | **121.5** (best 124.9) | **67.6** (best 68.1) |

What the sweep settled. The 21:0x text of this section said the operand feed from L2 into shared memory held both 128 x 128 kernels and advised
a bigger tile; that was wrong, and the sweep is what showed it:

1. **A bigger tile loses.** 256 x 128 halves the operand bytes per multiply-add and ran slower (98.2 against 106.8 fp8): it needs 255 registers
   a thread, is still one workgroup an SM, and the longer tile loop does not pay for the registers. 128 x 256 is worse again (59.9).
2. **A second workgroup an SM wins.** 128 x 64 loads 1.5 x the operand bytes per multiply-add of 128 x 128 and ran faster (117.9 against 106.8
   fp8, 66.1 against 58.0 fp16): at 109 to 113 registers two workgroups share an SM, and one's barriers, slab loads and epilogue run under the
   other's multiply-adds. So the feed was never the limit at 128 x 128; the serialization at one workgroup an SM was.
3. **A third workgroup an SM is one too many.** 64 x 64 (66 registers) fell back to 104.2: at that tile each loaded operand tile is reused by
   fewer multiply-adds (twice the shared-memory traffic per multiply-add of 128 x 128), and that does begin to cost.
4. **The staged, coalesced epilogue is worth 3 to 6 %** at either tile (92.5 against 104 to 107 at 128 x 128; 117.9 against 121.5 at 128 x 64):
   the scattered matrix store of 128 MB of f32 costs more than the pass through shared memory.
5. **Two shared slabs with one barrier a slab lose** at both tiles (55.4 and 89.0 fp8): inside the 48 KB each slab must be half as deep, so there
   are two k-steps between barriers instead of four, and that chain of multiply-adds is too short to cover a barrier.

What is left to gain is inside the kernel: the two workgroup barriers per slab
(per 128 of K for fp8, 64 for f16) and the operand path through registers (a global load into registers, a store into shared memory, then the
cooperative-matrix load out of shared memory). Not built, each an emitter change plus a measurement: (a) more k-steps between barriers, which
means a deeper slab: at 128 x 64 a 256-deep fp8 slab needs 52,224 bytes, over the 49,152 limit, so it goes with (b) a 96 x 64 tile (43,520 bytes at
256 deep); and (c) for the GPU OS, the narrow tile in the worker's product op (`gen_worker.py` still emits the 128 x 128 kernel): one module,
gated as every change there is.

## What is NOT in this folder, and why

- **Our own sm_120 machine code for the product kernel.** The compiler tree holds a second layer: `gen_ptx.py` lowers `OpCooperativeMatrixMulAddKHR`
  to `mma.sync`, and the T1 back end (`asm_sm120.py`, `forms_sm120.py`, `general_emit.py`, `cubin_write.py`) assembles sm_120 instructions
  (HMMA / IMMA forms) into our own images, launched through `VK_NV_cuda_kernel_launch`. That layer IS the compiler back end, and its image of
  this product kernel failed its gate on 2026-12-04 (the kernel spun on the ring's polls under the OS's protocol). This folder runs the
  cooperative-matrix path, where the driver does the lowering from our SPIR-V. If the team needs the machine-code side too, it is a separate
  folder with the T1 back end in it, not an addition to this one.
- The GPU OS worker (`vkworker.cpp`, `gen_worker.py`): the resident program that runs many products and sections per launch over a ring of
  jobs. This folder's `tc_gemm.cpp` is one product per command buffer, which is all the tensor-core path needs.
- **bf16, int8, f32 and f64 products.** The card's table offers bf16 and int8 shapes (nothing here uses them: each is the fp16 kernel with the
  component type changed, plus the matching capability). It offers no f32 or 64-bit inputs at all: f32 is only ever the accumulator.
