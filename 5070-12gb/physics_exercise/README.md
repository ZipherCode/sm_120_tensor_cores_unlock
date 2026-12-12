# The physics exercise

One simulation, run twice on the same card, side by side: on the left the card as it is **without** the tensor-core path (FP32 on the
ordinary shader cores), on the right the **same time step on the tensor cores**. Both sides are held to the same GPU time, so how far
each tank gets is the speed-up, and you can watch it: the ratio of the two step counters is the caption's number.

![the window after 45 frames](screenshot.png)

```
run_physics.cmd          builds everything, prints the numbers (`build\5070-12gb\physics_exercise\physics_log.txt`), opens the window
run_physics.cmd bench    the numbers only
physics.exe [N]                          the window (N = 2048 by default; a multiple of 128, 512 .. 4096)
physics.exe bench [N] [steps]            the numbers
physics.exe shot <file.bmp> [N] [frames] the window's loop without a window; saves the last frame
```

Keys in the window: Space pause, R restart, Esc quit. Both tanks restart when the stock one has done 2,048 steps.

**Equal GPU time.** Every frame each side is credited 16 ms of GPU time and charged what the GPU's own timestamps say its steps took. Steps
come whole, so the remainder stays on the account and is settled in the following frames; the two sides' GPU time (printed under each
panel) stays within one step of equal. The first version rounded each frame to whole steps instead: the stock side ran one 13 ms step a
frame against nine unlocked steps in 16.6 ms, and the tanks drifted apart 9 : 1 under a caption that said 7x. The caption is now the
lap's steps per GPU second, unlocked over stock, from the same counters the window shows.

## Why this simulation

A tensor core does one thing: `C += A * B` on small dense tiles. So the exercise is a simulation whose time step **is** dense matrix
multiplication, not one that merely contains some.

The tank is N x N cells of water. A paddle on the left sends plane waves at a wall with two slits (the interference fan on the far side),
rain falls, a rock scatters, the rim absorbs. The solver is spectral: the wave equation `u_tt = c^2 laplacian(u)` is diagonal in the
tank's own cosine modes, so every mode is advanced **exactly** over the step by a 2 x 2 rotation (no CFL limit, no numerical dispersion),
and everything local is applied in physical space. One step:

```
U^ = D U D^T,   V^ = D V D^T        4 matrix products     D = the N x N cosine-transform matrix
(U^, V^) <- rotate every mode        element-wise          + a short-wave filter (viscosity)
U  = D^T U^ D,  V  = D^T V^ D        4 matrix products
(U, V)  <- paddle, rain, mask        element-wise          mask = rock, wall, absorbing rim
```

Eight N x N x N products a step: 16 N^3 = **137 GFLOP a step at N = 2048**, against about 4 N^2 = 17 MFLOP of everything else.
The kernels compute `out = A W^T`, so `T = D U^T` followed by `D T^T` is `D U D^T`: the first operand is `D` (or `D^T`) both times and
no transpose is ever stored.

## The two sides

| | STOCK | UNLOCKED |
|---|---|---|
| the product | `ph_sgemm_f32.spv`: tiled FP32 SGEMM, FMA on the shader cores | `ph_gemm_f16_h.spv` then the shipped `build\5070-12gb\bin\tc_gemm_f16_w128x64x64e.spv`: `OpCooperativeMatrixMulAddKHR` 16 x 16 x 16, fp16 |
| capabilities the modules declare | `Shader`, `VulkanMemoryModel` | + `CooperativeMatrixKHR`, `Float16`, `GroupNonUniform`, `StorageBuffer16BitAccess` |
| operands | f32 | f16 (f16 slab accumulators folded into f32, as in the shipped kernel) |
| the element-wise stages | `ph_modal_f32`, `ph_phys_f32` | `ph_modal_f16`, `ph_phys_f16` (the same code, storing f16) |

`ph_gemm_f16_h` is `gen_tc_wide.build_gemm("f16", 128, 64, 64, 4, 2, epi="staged")` with one change: its epilogue stores f16, so a product
can be the next product's operand without a conversion pass. The second product of each transform is the shipped kernel, byte for byte.

**The stock side is not a straw man.** A loop of nothing but FP32 FMAs, with no memory traffic at all, measures 20 TFLOP/s on the RTX 5070
through this driver; the stock SGEMM runs at 12 to 13, about 60 % of that, which is where a well-tuned SGEMM sits. (Its first version ran
at 5; the shared-memory layout that fixed it is described in `gen_physics.py`, `build_sgemm`.)

## Measured (RTX 5070, driver 610.88, 2026-12-11, N = 2048, 512 steps, GPU timestamps)

| | STOCK | UNLOCKED | |
|---|---|---|---|
| the product kernel alone | 12.4 TFLOP/s | 95.3 TFLOP/s | 7.7x |
| the whole step | 13.05 ms = 76.6 steps/s | 1.93 ms = 517.4 steps/s | **6.8x** |
| simulated time against the clock | 1.5x real time | 10.3x real time | |

Run to run the whole-step figure moved between 6.8x and 7.5x here (the card's clock under the two loads).

The two tanks are independent implementations of the same physics (FP32 FMA against fp16 tensor tiles), started from rest and driven by
the same paddle and the same rain. After N steps the unlocked field differs from the stock one by: 128 steps 1.3 % RMS, 512 steps 5.0 %,
2,048 steps (16,384 products deep) 6.4 %. That difference is fp16: half-precision operands and half-precision slab sums, compounded
through every product. `bench` fails if it passes 10 %, if either field is not finite, or if either tank has no waves.

## Files

| file | what it is |
|---|---|
| `gen_physics.py` | the six modules, written with the folder's emitter (`..\spirv\gen_spirv.py`); `build\5070-12gb\physics_exercise\bin\*.spv`, our disassembly in `...\dis\*.txt` |
| `physics.cpp` | the tank, the two pipelines, the bench, the window (Win32 + GDI; the picture is read back at N/4 x N/4). Includes `..\tc_gemm.cpp` for the device, verbatim |
| `build_physics.cmd`, `run_physics.cmd` | the build and the road |
