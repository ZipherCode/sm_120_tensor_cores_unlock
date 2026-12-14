# How it works

This page describes how the matrix products reach the tensor cores of an sm_120 card through Vulkan, how the kernels are built, and how the
checks work. Measured results are in the folder READMEs ([5060 Ti](../5060-16gb/README.md), [5070](../5070-12gb/README.md)); the tile experiments that
led to the shipped kernels are in [tile-sweep.md](tile-sweep.md).

Nothing here bypasses a restriction. `VK_KHR_cooperative_matrix` and `VK_EXT_shader_float8` are ordinary Khronos extensions that the NVIDIA driver
exposes; the project turns them on, writes SPIR-V that uses them, and measures the result.

## Pieces

| Piece | Role |
|---|---|
| `spirv/spv.py` | SPIR-V writer and disassembler. Opcodes and enumerants come from the published grammar in `third_party/SPIRV-Headers`. |
| `spirv/gen_spirv.py` | Emitter for the f32 -> fp8 e4m3 pack module and the 128 x 128 fp8 cooperative-matrix GEMM. |
| `spirv/gen_tc16.py` | Emitters for the fp16 GEMMs (16 x 16 x 16 f16 tiles): fast, f32-accumulate, and plain (unstaged). |
| `spirv/gen_tc_wide.py` | Parametrised emitter for any tile shape, fp8 or f16. The two narrow-tile kernels are made from it. |
| `make_modules.py` | Calls the emitters, writes the SPIR-V modules and a disassembly of each into `build/<folder>/bin` and `build/<folder>/dis`. |
| `vkprobe.cpp` | Prints the device's cooperative-matrix table, the fp8 feature bits and the queue families. Enumeration only. |
| `tc_gemm.cpp` | The runner: creates the device with the tensor-core features enabled, uploads data, dispatches the pack then the GEMM, checks against the host, times the rate, prints driver statistics. |

The runner loads `libvulkan.so.1` on Linux or `vulkan-1.dll` on Windows. Headers come from `third_party/`. Both platforms use the same SPIR-V
modules and Vulkan feature chain. The build needs no Vulkan SDK, CUDA toolkit or glslang.

## What `bash run.sh` and `run.cmd` run

CMake compiles and runs `vkprobe.cpp` to read the selected device's name, respecting `TC_DEVICE`. `GPU_VARIANT` can force a profile when
building on another machine. The Linux launcher also offers `bash run.sh probe`, which builds just the probe with `-DTC_PROBE_ONLY=ON`.
See the [Linux quickstart](../README.md#linux) for the available commands.

1. Build the programs and emit the seven modules: `tc_pack`, `tc_gemm_fp8`, `tc_gemm_f16`, `tc_gemm_f16_fast`, `tc_gemm_f16_plain`,
   `tc_gemm_fp8_w128x64x128e`, `tc_gemm_f16_w128x64x64e`.
2. `vkprobe`: print the cooperative-matrix table.
3. `tc_gemm check <kernel>`: the product on the tensor cores against the host. The integer dataset must be bit-identical.
4. `tc_gemm rate <kernel>`: TFLOP/s on device-local buffers (default M 16384, N 2048, K 2048; 5 warm-up launches, then 20 timed ones; best and median printed).

Other runner commands:

```
tc_gemm check f16 512 256 2048                 another size (M, N multiples of the kernel's tile; K a multiple of 128)
tc_gemm rate fp8 8192 4096 4096                likewise
tc_gemm rate fp8_w128x64x128e 16384 2048 2048 3000    a fourth number sets the count of timed launches
tc_gemm stats fp8_w128x64x128e                 what the driver made of a module: registers a thread, spills, shared memory
                                               (VK_KHR_pipeline_executable_properties)
```

Without a kernel word the default is `fp8`. Kernel words: `fp8`, `fp8_w128x64x128e`, `f16_w128x64x64e`, `f16_fast`, `f16`, `f16_plain`.
For rates, `fp8_w128x64x128e` and `f16_w128x64x64e` were the fastest of each format on the 5060 Ti; `f16` is the kernel to use if every multiply-add must
accumulate in f32.

## What activates the tensor cores (three places)

### 1. The device

`tc_gemm.cpp`, `init_device()`: the device is created with the extensions `VK_KHR_cooperative_matrix` and `VK_EXT_shader_float8` and this feature chain:

```
VkPhysicalDeviceShaderFloat8FeaturesEXT        shaderFloat8 = 1, shaderFloat8CooperativeMatrix = 1
VkPhysicalDeviceCooperativeMatrixFeaturesKHR   cooperativeMatrix = 1
VkPhysicalDeviceVulkan12Features               shaderFloat16, shaderInt8, storageBuffer8BitAccess, vulkanMemoryModel, vulkanMemoryModelDeviceScope
VkPhysicalDeviceVulkan11Features               storageBuffer16BitAccess
```

Without the first two the pipeline will not compile; without the memory-model features the module's `OpCapability VulkanMemoryModel` is refused.

### 2. The module

`spirv/gen_spirv.py`, `build_gemm()` and `emit_gemm_tile()`. The fp8 module declares

```
OpCapability CooperativeMatrixKHR   OpCapability Float8CooperativeMatrixEXT   OpCapability Float8EXT   OpCapability Float16   OpCapability VulkanMemoryModel
OpExtension "SPV_KHR_cooperative_matrix"   OpExtension "SPV_EXT_float8"
```

and uses four cooperative-matrix types: A = fp8 16 x 32 (`MatrixA`), B = fp8 32 x 16 (`MatrixB`), an f16 16 x 16 accumulator and an f32 16 x 16 accumulator.
One workgroup of 256 threads (8 subgroups of 32) owns a 128 x 128 output tile; each subgroup owns 2 x 4 accumulator tiles (32 rows x 64 columns).
Per slab of 128 of K: the slab of A and of W is staged in shared memory (padded rows, 144 bytes); then for each of the 4 k-steps of 32 the subgroup
loads its A and B pieces with `OpCooperativeMatrixLoadKHR` and issues `OpCooperativeMatrixMulAddKHR` into the f16 accumulators (32 of them in the
module: 8 tiles x 4 k-steps); at the slab's end the f16 block sums are converted and added into the f32 accumulators. The driver lowers each
`OpCooperativeMatrixMulAddKHR` on the 16 x 16 x 32 fp8 shape to the card's tensor-core instruction. That one opcode is the tensor-core path;
everything else in the module is addressing, staging and the epilogue.

**fp16 kernel** (`spirv/gen_tc16.py`, `build_gemm_f16()`): the same path with the f16 shape: A = f16 16 x 16, B = f16 16 x 16, an f32 16 x 16
accumulator, `OpCooperativeMatrixMulAddKHR` on 16 x 16 x 16, accumulating straight into f32. Per slab of 64 of K the 128 x 64 pieces of A and of W are
staged in shared memory (256 threads x 4 uvec4 each per matrix, padded rows of 144 bytes, 36,864 bytes in all); the next slab's pieces are prefetched
into registers while this slab is multiplied (4 k-steps of 16, each 2 + 4 tile loads and 8 MulAdds per subgroup, 32 MulAdds in the module), with a
workgroup barrier around the swap. The epilogue loads the bias as a 16 x 16 matrix from the bias row with a row stride of 0 and computes
`out = acc * os + bias` with `OpMatrixTimesScalar` and `OpFAdd` on the matrices, stored row-major with `OpCooperativeMatrixStoreKHR`.
Capabilities: `CooperativeMatrixKHR`, `Float16`, `GroupNonUniform`, `VulkanMemoryModel`.

**Fast fp16 kernel** (`build_gemm_f16_fast()`, `f16_fast`): the same loop with the fp8 kernel's accumulation scheme. The 4 k-steps of each 64-deep slab
accumulate into 8 f16 matrices (the table row `16x16 x16 f16 f16 f16 f16`), and at the slab's end each is converted (`OpFConvert`) and added
(`OpFAdd`) into the f32 accumulators. On the 5060 Ti this ran 1.5 x faster than the f32-accumulate kernel (see the results table); that is a measurement of
this driver and card, not a general statement about GeForce hardware. The integer dataset stays exact: every slab sum is an integer below 2,048,
which f16 holds exactly. The random dataset carries one f16 rounding per slab sum: measured 0.040 % of max |ref| at K 1,024 and 0.038 % at K 2,048,
against a tolerance of 4 % / 0.5 %. A two-slab block (128 of K, as in the fp8 kernel) was measured slower (47.2 against 57.7 TFLOP/s) and less
exact (0.055 %), so the block is one slab. 174 registers a thread, 36,864 bytes of shared memory.

**Narrow-tile kernels** (`spirv/gen_tc_wide.py`; `fp8_w128x64x128e`, `f16_w128x64x64e`): the same staged loop with f16 slab accumulators folded into f32,
on a 128 x 64 output tile. The 8 subgroups are arranged 4 x 2, each owning 32 rows x 32 columns = 2 x 2 accumulator tiles (4 f16 and 4 f32 a subgroup
instead of 8 and 8). The slab is 128 of K for fp8 (4 k-steps of 32) and 64 for fp16 (4 k-steps of 16); shared memory is 27,648 bytes (padded rows of
144 bytes). The halved accumulator set brings the kernel to 113 registers a thread (`stats`), so an SM's 65,536 registers hold two workgroups of 256
threads, and the second one's multiply-adds run through the first one's barriers, slab loads and epilogue.

The epilogue of the narrow kernels is staged: each subgroup stores its tiles into its own 2 KB region of the A slab's shared memory with
`OpCooperativeMatrixStoreKHR` (two tiles side by side, stride 8 uvec4), a subgroup barrier, then every lane reads back 4 uvec4, scales, adds the bias and
stores 16-byte vec4 words row-major. That writes the 128 MB of f32 output coalesced instead of through the matrix store's scattered pattern, which was
worth 3 to 6 % in the sweep. Dispatch `(N / 64, M / 128, 1)`; M a multiple of 128, N of 64, K of 128. Checks: bit-identical on the integer dataset for
both; on the random dataset 0.037 % / 0.0076 % (fp8) and 0.040 % / 0.0061 % (fp16) of max |ref| against the 4 % / 0.5 % tolerance, the same figures
as `fp8` and `f16_fast`, because the same slab depth gives the same slab sums in the same order.

**Plain fp16 kernel** (`build_gemm_f16_plain()`, `f16_plain`): the kernel to read first. The same product with no staging: every A and B tile is loaded straight
from the buffer (A row-major with stride K, B column-major out of W with stride K), one loop over K in steps of 16. Same result, a lower rate.

### 3. The shape

The driver only accepts shapes listed in the device's cooperative-matrix table; `vkprobe` prints it. On the 5060 Ti (driver 0x93d58000, Vulkan 1.4.325)
the table has 15 entries, of which these are the ones the kernels use:

```
16x16 x16   f16      f16      f16 f16   subgroup     <- slab accumulator of f16_fast and f16_w128x64x64e
16x16 x16   f16      f16      f32 f32   subgroup     <- f16 and f16_plain
16x16 x32   fp8-e5m2 fp8-e5m2 f16 f16   subgroup
16x16 x32   fp8-e5m2 fp8-e5m2 f32 f32   subgroup
16x16 x32   fp8-e4m3 fp8-e4m3 f16 f16   subgroup     <- block accumulator of fp8 and fp8_w128x64x128e
16x16 x32   fp8-e4m3 fp8-e4m3 f32 f32   subgroup
```

`tc_gemm` checks that the e4m3 -> f16 row is present before it builds a pipeline and stops with a message if it is not. The f16 row is present on every
NVIDIA card with cooperative matrices.

## The modules' interfaces

`tc_pack`: 256 threads a workgroup, one element each. Push constants `{u32 M, u32 F, u32 Kpad, f32 inv}`. Binding 0 = X (f32, M rows of F, row stride F),
binding 1 = O (fp8, M rows of Kpad). Element i goes to row i / Kpad, column i % Kpad; columns past F are written as 0 (the K padding). Value:
`clamp(x * inv, -448, 448)` converted to e4m3. Dispatch `((M * Kpad + 255) / 256, 1, 1)`.

`tc_gemm_fp8`: 256 threads a workgroup, one 128 x 128 tile. Push constants `{u32 M, u32 N, u32 K, u32 mode, f32 os, f32 inv_next, u32 fmamode (unused), u32 amax_word}`.
Bindings: 0 = A (fp8, M x K row-major), 1 = W (fp8, N x K row-major: the weight matrix stored transposed, so the product is A W^T), 2 = bias (f32, N),
3 = fp8 output (mode 0), 4 = f32 output (mode 1, M x N row-major), 5 = u32 words (mode 0 writes the row block's amax there). Dispatch `(N / 128, M / 128, 1)`;
M, N, K multiples of 128. Epilogue: `v = fma(acc, os, bias[col])`; mode 1 stores v as f32; mode 0 stores `clamp(relu(v) * inv_next, -448, 448)` as fp8 and
atomically maxes `relu(v)` into word `amax_word` of binding 5 (a delayed scale for a following layer). Unused bindings may be bound to any small buffer.

`tc_gemm_f16_fast`, `tc_gemm_f16`, `tc_gemm_f16_plain`: the same bindings and push constants, with A (M x K) and W (N x K) in f16 row-major; bindings 3 and 5 are
not declared; only N, K and os are read; mode 1 (f32 out) only: `out = (A W^T) * os + bias`. There is no f16 pack stage: the runner converts on the host with
round-to-nearest-even. Dispatch `(N / 128, M / 128, 1)`, M, N, K multiples of 128.

`tc_gemm_fp8_w128x64x128e`, `tc_gemm_f16_w128x64x64e`: the fp16 kernels' bindings and push constants (0 = A, 1 = W, 2 = bias, 4 = f32 output; only N, K
and os are read; mode 1 only), A (M x K) and W (N x K) row-major in fp8 e4m3 (after the pack) or in f16. Dispatch `(N / 64, M / 128, 1)`; M a multiple
of 128, N of 64, K of 128.

## How the check works

The integer dataset: X holds integers in -2..2, W holds the e4m3 codes of integers in -2..2, bias integers in -2..2. Every product and every partial sum
is an integer below 2,048, so the f16 block accumulation is exact and the f32 sums are exact: the device's output must be bit-identical to the host's.
A product that did not run, used the wrong shape, or addressed the tiles wrongly cannot pass. The random dataset (fp8 values with exponents 3..10,
X uniform in [-4, 4] packed by the device) is reported against the host's f64 sums with the f16 block tolerance (4 % of max |ref| for the largest
error, 0.5 % for the mean). The host reference decodes the very fp8 bytes the device holds (X as the pack wrote them), so only the summation order differs.

For the fp16 kernels the same two datasets run on f16 operands the host rounds itself. In `f16` and `f16_plain` the accumulation is f32, so the integer
dataset is again exact (bit-identical required) and the random one is held to 0.1 % of max |ref| for the largest error and 0.01 % for the mean. In
`f16_fast` the slab sums are f16: the integer dataset is still exact (bit-identical required) and the random one is held to 4 % / 0.5 %. The two
narrow-tile kernels have f16 slab sums too and are held the same way.

A passing check shows that the product was computed correctly through this path. The rate, compared with what the shader cores could deliver
(see the 5070's `proof.cmd` in [../5070-12gb/README.md](../5070-12gb/README.md)), indicates tensor-core use. Vulkan does not report which hardware unit executed an instruction.

## Not covered

- bf16, int8, f32 and f64 products. The card's table offers bf16 and int8 shapes; nothing here uses them (each would be the fp16 kernel with the
  component type changed and the matching capability). The table has no f32 or 64-bit inputs: f32 is only ever an accumulator.
- Machine-code-level paths (PTX, SASS, CUDA launch extensions). Everything here goes through SPIR-V and the driver's compiler.
