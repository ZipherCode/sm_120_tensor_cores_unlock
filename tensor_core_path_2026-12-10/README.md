# The tensor-core path, standalone (2026-12-10)

This folder is the smallest thing that switches on the RTX 5060 Ti's (sm_120) tensor cores for an fp8 matrix product and proves they ran.
It is self-contained: build it, run it, read the numbers. Nothing in it needs the GPU operating system (the ring, jobs, windows, workers)
or the program compiler (the front end, the thread-form sections, the sm_120 machine-code back end). Those stay where they are.

What it needs on the machine:
- Windows 11 with an NVIDIA driver that exposes Vulkan 1.3+ with `VK_KHR_cooperative_matrix` and `VK_EXT_shader_float8` (the 5060 Ti's
  driver does; `vkprobe.exe` tells you in one line if yours does not). The Vulkan loader is the `vulkan-1.dll` Windows ships. No Vulkan SDK.
- Visual Studio 2022 Build Tools (`cl.exe`). No CUDA toolkit, no nvcc, no glslang.
- Python 3 (3.13 here) for `make_modules.py`. No packages.

## The road, in order

```
build.cmd            cl.exe builds vkprobe.exe and tc_gemm.exe (edit the vcvars64 path at the top if yours differs)
run.cmd              1. python make_modules.py  our emitter writes bin\tc_pack.spv and bin\tc_gemm_fp8.spv (+ dis\*.txt, our own disassembly)
                     2. vkprobe.exe             the card's cooperative-matrix table (enumeration only; nothing runs on the card)
                     3. tc_gemm.exe check       X[M x K] * W[N x K]^T + bias on the tensor cores vs the host; the integer dataset must be BIT-IDENTICAL
                     4. tc_gemm.exe rate        the same kernel on device-local buffers, TFLOP/s (default M 16384, N 2048, K 2048)
```

`tc_gemm.exe check 512 256 2048` runs the check at another size (M, N, K multiples of 128); `tc_gemm.exe rate 8192 4096 4096` likewise.

## What is in the folder

| file | what it is | where it came from |
|---|---|---|
| `spirv/spv.py` | our SPIR-V writer and disassembler: opcodes and enumerants from the published grammar, a `Module` that assembles instruction by instruction | the GPU OS tree, `vulkan/spirv/spv.py`, verbatim |
| `spirv/gen_spirv.py` | our emitter: `build_pack()` (f32 -> fp8 e4m3) and `build_gemm()` (the fp8 cooperative-matrix GEMM). This is the whole tensor-core kernel, written as SPIR-V by hand through `spv.py` | `vulkan/spirv/gen_spirv.py`, verbatim |
| `make_modules.py` | calls the two builders, writes `bin\*.spv`, disassembles into `dis\*.txt`, counts the cooperative-matrix instructions | new |
| `vkprobe.cpp` | prints the device's cooperative-matrix table, the fp8 features, the queue families. Enumeration only | `vulkan/vkprobe.cpp`, verbatim |
| `tc_gemm.cpp` | the runner: creates the device with the tensor-core features switched on, uploads, dispatches pack then GEMM, checks against the host, times the rate | new, modeled on `vulkan/vkrun.cpp` |
| `build.cmd`, `run.cmd` | the build and the road | new |
| `bin/`, `dis/` | written by `make_modules.py` when you run it: the two modules and their disassembly. Not shipped; the folder is source only, `build.cmd` makes the executables | |
| `third_party/Vulkan-Headers` | the Khronos Vulkan headers (`vulkan_core.h`, `vk_platform.h`, `vk_video/*`), with their LICENSE.md (Apache-2.0 OR MIT) and the full texts of both licenses in `LICENSES/` | the Khronos Group |
| `third_party/SPIRV-Headers` | the SPIR-V grammar `spirv.core.grammar.json` that `spv.py` reads, with its LICENSE (the Khronos MIT-style license) | the Khronos Group |

The two modules this folder emits were byte-identical to the GPU OS's gated `coder_gemm_fast4.spv` and `coder_pack.spv` (checked 2026-12-10 with `cmp`),
so what the team runs here is exactly the product kernel the OS runs.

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

**3. The shape.** The driver only accepts shapes in the device's cooperative-matrix table. `vkprobe.exe` prints it; on the 5060 Ti (driver 0x93d58000,
Vulkan 1.4.325) it has 15 entries, the four fp8 rows being

```
16x16 x32   fp8-e5m2 fp8-e5m2 f16 f16   subgroup
16x16 x32   fp8-e5m2 fp8-e5m2 f32 f32   subgroup
16x16 x32   fp8-e4m3 fp8-e4m3 f16 f16   subgroup     <- the GEMM's block accumulator
16x16 x32   fp8-e4m3 fp8-e4m3 f32 f32   subgroup
```

`tc_gemm.exe` checks the e4m3 -> f16 row is present before it builds the pipeline and stops with a message if it is not.

## The two modules' interfaces

`tc_pack.spv`: 256 threads a workgroup, one element each. Push constants `{u32 M, u32 F, u32 Kpad, f32 inv}`. Binding 0 = X (f32, M rows of F,
row stride F), binding 1 = O (fp8, M rows of Kpad). Element i -> row i / Kpad, column i % Kpad; columns past F are written as 0 (the K padding).
Value: `clamp(x * inv, -448, 448)` converted to e4m3. Dispatch `((M * Kpad + 255) / 256, 1, 1)`.

`tc_gemm_fp8.spv`: 256 threads a workgroup, one 128 x 128 tile. Push constants `{u32 M, u32 N, u32 K, u32 mode, f32 os, f32 inv_next, u32 fmamode (unused), u32 amax_word}`.
Bindings: 0 = A (fp8, M x K row-major), 1 = W (fp8, N x K row-major: the weight matrix stored transposed, so the product is A W^T),
2 = bias (f32, N), 3 = fp8 output (mode 0), 4 = f32 output (mode 1, M x N row-major), 5 = u32 words (mode 0 writes the row block's amax there).
Dispatch `(N / 128, M / 128, 1)`: workgroup x is the column tile, y the row tile. M, N, K multiples of 128.
Epilogue: `v = fma(acc, os, bias[col])`; mode 1 stores v as f32; mode 0 stores `clamp(relu(v) * inv_next, -448, 448)` as fp8 and atomically maxes
`relu(v)` into word `amax_word` of binding 5 (the next layer's delayed scale). Unused bindings may be bound to any small buffer.

## How the check proves the product ran on the tensor cores

The integer dataset: X holds integers in -2..2, W holds the e4m3 codes of integers in -2..2, bias integers in -2..2. Every product and every partial
sum is an integer below 2,048, so the f16 block accumulation is exact and the f32 sums are exact: the device's output must be bit-identical to the host's.
A product that did not run, ran the wrong shape, or addressed the tiles wrongly cannot pass. The random dataset (fp8 values with exponents 3..10,
X uniform in [-4, 4] packed by the device) is reported against the host's f64 sums with the f16 block tolerance; the host reference decodes the very
fp8 bytes the device holds (X as the pack wrote them), so only the summation order differs.

## Results on the 5060 Ti

- 2026-12-10 15:11: build OK (both executables); the modules emitted and byte-identical to the gated ones; `vkprobe.exe` as printed above.
- `tc_gemm.exe check` and `rate`: PENDING. The card was running a training campaign when the kit was built; the numbers go here once it has run.

## What is NOT in this folder, and why

- **Our own sm_120 machine code for the product kernel.** The compiler tree holds a second layer: `gen_ptx.py` lowers `OpCooperativeMatrixMulAddKHR`
  to `mma.sync`, and the T1 back end (`asm_sm120.py`, `forms_sm120.py`, `general_emit.py`, `cubin_write.py`) assembles sm_120 instructions
  (HMMA / IMMA forms) into our own images, launched through `VK_NV_cuda_kernel_launch`. That layer IS the compiler back end, and its image of
  this product kernel failed its gate on 2026-12-04 (the kernel spun on the ring's polls under the OS's protocol). This folder runs the
  cooperative-matrix path, where the driver does the lowering from our SPIR-V. If the team needs the machine-code side too, it is a separate
  folder with the T1 back end in it, not an addition to this one.
- The GPU OS worker (`vkworker.cpp`, `gen_worker.py`): the resident program that runs many products and sections per launch over a ring of
  jobs. This folder's `tc_gemm.cpp` is one product per command buffer, which is all the tensor-core path needs.
