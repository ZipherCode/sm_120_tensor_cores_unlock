# Tile sweep and where the rate goes

Measurements on the RTX 5060 Ti 16 GB, driver 0x93d58000, Vulkan 1.4.325, one machine. A rate moves with the card's clock between runs, so compare
kernels inside one run and read a single number as that run's. Background on the kernels is in [how-it-works.md](how-it-works.md); the headline
results are in [../5060-16gb/README.md](../5060-16gb/README.md).

## Driver statistics

`tc_gemm stats <kernel>` prints the driver's figures for a compiled module:

- Registers a thread: `fp8` 176, `f16_fast` 174, `f16` 142, `f16_plain` 122, the two narrow-tile kernels 113.
- Shared memory: 36,864 bytes for the 128 x 128 staged kernels, 27,648 bytes for the narrow ones.
- Stack: 0 everywhere (no spills).
- The "Local Memory Size" the driver reports is 2^36 for every module, including the 16-register pack kernel, so it carries no information here.

An SM holds 65,536 registers. At 142 or more registers a thread it holds one workgroup of 256 threads; at 113 it holds two.

## The sweep

Emitted by `spirv/gen_tc_wide.py`. Every form was checked first on the integer dataset (all bit-identical), then rated at 16384 x 2048 x 2048 with f32 output.
Figures are TFLOP/s, the warmed median inside one session unless marked "best of 3" (an earlier timing method). fp8 slabs are 128 deep and f16 slabs 64
deep unless marked; the subgroups are 4 x 2 across the tile unless marked; the epilogue is the direct matrix store unless marked "staged".
"Workgroups an SM" is what the 65,536-register file holds at the measured register count.

| tile M x N (x K slab) | registers | workgroups an SM | fp8 | fp16 (f16 slab sums) |
|---|---|---|---|---|
| 128 x 128, shipped `fp8` / `f16_fast` (staged epilogue) | 176 / 174 | 1 | 106.8 | 58.0 |
| 128 x 128, `gen_tc_wide` form | | 1 | 92.5 (best of 3) | |
| 256 x 128 (x 64 / x 32) | 255 | 1 | 98.2 | 53.4 |
| 256 x 128, subgroups 8 x 1 | 255 | 1 | 91.4 (best of 3) | |
| 128 x 256 | 255 | 1 | 59.9 | 52.1 |
| 128 x 128, two shared slabs (x 64 / x 32), one barrier a slab | 135 | 1 | 55.4 | 28.8 |
| 128 x 64, two shared slabs (x 64 / x 32), one barrier a slab | 79 | 3 | 89.0 | 47.6 |
| 128 x 64 | 109 | 2 | 117.9 | 66.1 |
| 64 x 128 | | 2 | 117.7 | 65.7 |
| 128 x 64, subgroups 8 x 1 | 111 | 2 | 114.3 | 63.9 |
| 64 x 64 | 66 | 3 | 104.2 | 53.8 |
| **128 x 64, staged epilogue: shipped `fp8_w128x64x128e` / `f16_w128x64x64e`** | 113 | 2 | **121.5** (best 124.9) | **67.6** (best 68.1) |

## What the sweep showed

1. **A bigger tile lost.** 256 x 128 halves the operand bytes per multiply-add and ran slower (98.2 against 106.8 fp8): it needs 255 registers a thread,
   is still one workgroup an SM, and the longer tile loop does not pay for the registers. 128 x 256 is worse again (59.9).
2. **A second workgroup an SM won.** 128 x 64 loads 1.5 x the operand bytes per multiply-add of 128 x 128 and ran faster (117.9 against 106.8 fp8, 66.1
   against 58.0 fp16): at 109 to 113 registers two workgroups share an SM, and one's barriers, slab loads and epilogue run under the other's
   multiply-adds. The operand feed from L2 was not the limit at 128 x 128; the serialization at one workgroup an SM was.
3. **A third workgroup an SM was one too many.** 64 x 64 (66 registers) fell back to 104.2: each loaded operand tile is reused by fewer multiply-adds
   (twice the shared-memory traffic per multiply-add of 128 x 128), and that begins to cost.
4. **The staged, coalesced epilogue was worth 3 to 6 %** at either tile (92.5 against 104 to 107 at 128 x 128; 117.9 against 121.5 at 128 x 64): the
   scattered matrix store of 128 MB of f32 costs more than the pass through shared memory.
5. **Two shared slabs with one barrier a slab lost** at both tiles (55.4 and 89.0 fp8): inside the 48 KB of shared memory each slab must be half as
   deep, so there are two k-steps between barriers instead of four, and that chain of multiply-adds is too short to cover a barrier.

## What is left

The remaining cost is inside the kernel: the two workgroup barriers per slab (per 128 of K for fp8, 64 for f16) and the operand path through registers
(a global load into registers, a store into shared memory, then the cooperative-matrix load out of shared memory). Ideas not built, each an emitter change
plus a measurement: (a) more k-steps between barriers, which means a deeper slab; at 128 x 64 a 256-deep fp8 slab needs 52,224 bytes, over the 49,152-byte
limit, so it would go with (b) a 96 x 64 tile (43,520 bytes at 256 deep).

On the 5070 folder, `demo/sweep.py` and `demo/sweep.ps1` re-run this kind of sweep on that card; see [../5070-12gb/README.md](../5070-12gb/README.md).
