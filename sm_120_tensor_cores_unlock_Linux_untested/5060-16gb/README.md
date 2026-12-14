# RTX 5060 Ti (16 GB)

Tensor-core matrix products in fp8 and fp16 on the RTX 5060 Ti (sm_120), through SPIR-V cooperative-matrix kernels and `VK_KHR_cooperative_matrix`.
These are ordinary Khronos extensions that the NVIDIA driver exposes; nothing is bypassed. Research code; read the disclaimer in the
[root README](../README.md).

Build from the repository root with `bash run.sh` on [Linux](../README.md#linux) or `.\run.cmd` on Windows. Both detect the card and build this profile with CMake. Outputs go to
`build\5060-16gb\`. This folder holds only the card's road (`run.cmd`) and this write-up; the sources are at the root.

## Tested on

| | |
|---|---|
| GPU | GeForce RTX 5060 Ti 16 GB |
| OS | Windows 11 |
| Driver | 0x93d58000 (as the Vulkan device reports it), Vulkan 1.4.325 |
| Date | 2026-12-10 |

One machine, one driver. Rates depend on clocks, temperature and the rest of the system.

## Results

Measured in one run of `run.cmd` at 16384 x 2048 x 2048, f32 output. The rate is host-timed from submit to fence (so it includes launch overhead): best and
median of 20 timed launches after 5 warm-ups. The check columns are the tolerance-based verdicts described in [docs/how-it-works.md](../docs/how-it-works.md).

| kernel | check, integer dataset | check, random dataset (max / mean error) | best of 20 | median of 20 |
|---|---|---|---|---|
| `fp8_w128x64x128e` | bit-identical | 0.037 % / 0.0076 % (tolerance 4 % / 0.5 %) | 1.106 ms = **124.3 TFLOP/s** | 116.8 TFLOP/s |
| `f16_w128x64x64e` | bit-identical | 0.040 % / 0.0061 % (tolerance 4 % / 0.5 %) | 2.014 ms = **68.2 TFLOP/s** | 67.7 TFLOP/s |
| `fp8` (128 x 128 tile) | bit-identical | 0.037 % / 0.0076 % (tolerance 4 % / 0.5 %) | 1.281 ms = 107.3 TFLOP/s | 104.0 TFLOP/s |
| `f16_fast` (128 x 128 tile) | bit-identical | 0.040 % / 0.0061 % (tolerance 4 % / 0.5 %) | 2.364 ms = 58.1 TFLOP/s | 53.9 TFLOP/s |
| `f16` (f32 accumulate) | bit-identical | 0.000 % / 0.0000 % (tolerance 0.1 % / 0.01 %) | 3.591 ms = 38.3 TFLOP/s | 36.4 TFLOP/s |

All checks pass. `f16_plain` (unstaged, the kernel to read first) was measured in an earlier run at 8.229 ms = 16.7 TFLOP/s.

Longer runs of the same kernels: `rate fp8_w128x64x128e 16384 2048 2048 3000` (3,000 timed launches) gave best 125.3 TFLOP/s and median 121.6;
`rate fp8` over 1,500 launches gave best 108.1 and median 106.5.

Clock variance: a rate moves with the card's clock between runs. Across runs on 2026-12-10 the 128 x 128 fp8 kernel read between 88 and 108 TFLOP/s.
Compare kernels inside one run; read a single number as that run's, not the kernel's. Inside the run above, the narrow-tile kernels were 16 % (fp8)
and 17 % (fp16) faster than the 128 x 128 ones.

Reading the table, as measured on this card and driver: fp8 (`fp8`, 107.3) ran at 1.8 x the f16-accumulate fp16 kernel (`f16_fast`, 58.1) and 2.8 x the
f32-accumulate one (`f16`, 38.3). The f16-accumulate fp16 kernel ran 1.5 x faster than the f32-accumulate one, with the exact integer dataset still
bit-identical and the random-data error still under 0.05 % of the largest value. Other cards and drivers may differ.

## Kernels

| word | what |
|---|---|
| `fp8_w128x64x128e` | fp8 e4m3, 128 x 64 output tile, 128-deep K slab, staged epilogue. Fastest fp8 here. |
| `f16_w128x64x64e` | fp16, same tile, 64-deep K slab. Fastest fp16 here. |
| `fp8` | fp8, 128 x 128 tile. |
| `f16_fast` | fp16, 128 x 128 tile, f16 slab accumulators folded into f32. |
| `f16` | fp16, 128 x 128 tile, every multiply-add accumulated in f32. Use when f32 accumulation is required. |
| `f16_plain` | fp16 with no shared-memory staging; the simplest to read. |

fp8 operands go through a pack module (f32 -> e4m3) first; fp16 operands are converted on the host.

## What `run.cmd` does

1. Emits the SPIR-V modules and their disassembly.
2. `vkprobe`: prints the card's cooperative-matrix table.
3. `tc_gemm check` for `fp8`, `fp8_w128x64x128e`, `f16_w128x64x64e`, `f16_fast`, `f16`: the product on the tensor cores against the host. The integer dataset must be bit-identical; a random dataset is reported against a tolerance.
4. `tc_gemm rate` for the same five kernels.

Other commands: `tc_gemm check f16 512 256 2048` (another size), `tc_gemm rate fp8 8192 4096 4096`, `tc_gemm stats fp8_w128x64x128e` (registers, spills, shared memory as the driver reports them).

## Where the rate goes, in short

On this card the 128 x 128 kernels used 174 to 176 registers a thread, so one workgroup fit on an SM. A 128 x 64 tile with a staged, coalesced epilogue needs
113 registers, so two workgroups share an SM and one's barriers and loads overlap the other's multiply-adds. That moved fp8 from about 107 to about 121 TFLOP/s
and fp16 from about 58 to about 68 in the sweep. Larger tiles and double-buffered shared slabs were measured and lost. The full table and the register
figures are in [docs/tile-sweep.md](../docs/tile-sweep.md).

## More

- [docs/how-it-works.md](../docs/how-it-works.md): the three places the tensor cores are switched on (device, module, shape), the module interfaces, how the check works.
- [docs/tile-sweep.md](../docs/tile-sweep.md): the tile experiments.
- The 5070 variant, with the proof demo and the physics exercise: [../5070-12gb/README.md](../5070-12gb/README.md).
