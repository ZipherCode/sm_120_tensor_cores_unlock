# RTX 5070 (12 GB)

The 5070 variant of the project. It builds and runs the same kernels as the 5060 Ti variant (see [../5060-16gb/README.md](../5060-16gb/README.md) and
[../docs/how-it-works.md](../docs/how-it-works.md)) and adds three things that exist only for this card so far: a verification demo (`proof.cmd`), a live
`nvidia-smi` view (`live.cmd`), and a physics exercise that runs one wave simulation on the shader cores and on the tensor cores.

Research code; read the disclaimer in the [root README](../README.md). Tested on one GeForce RTX 5070 12 GB, Windows 11, one driver (610.88).

## What is different from the 5060 Ti folder

- Same kernels, same road: `run.cmd` (from the repository root) detects the card, builds, then runs the kernel checks and rates. Outputs are in `build\5070-12gb\`.
- Extra programs built for this card: `proof.exe` (`demo\`) and `physics.exe` (`physics_exercise\`).
- Tile and kernel choices were tuned on the 5060 Ti. The same shipped kernels run on the 5070 and pass their checks; whether another tile would be faster on
  this card has not been measured (`demo\sweep.ps1` is there to find out).

## Results on this card

GEMM TFLOP/s for the shipped kernels are not tabulated here: run `run.cmd` to see your card's numbers (best and median of 20 launches per kernel). Rates move with the
card's clock between runs.

The one set of 5070 figures recorded in the repository is the physics exercise (RTX 5070, driver 610.88, 2026-12-11, N = 2048, 512 steps, GPU timestamps):

| | FP32 shader-core baseline | tensor cores (fp16) | ratio |
|---|---|---|---|
| the product kernel alone | 12.4 TFLOP/s | 95.3 TFLOP/s | 7.7x |
| the whole step | 13.05 ms = 76.6 steps/s | 1.93 ms = 517.4 steps/s | 6.8x |
| simulated time against the clock | 1.5x real time | 10.3x real time | |

The whole-step ratio varied from run to run (6.8x to 7.5x in the original runs; a later run on the same machine gave 6.6x). Details, and what the two sides are,
in [physics_exercise/README.md](physics_exercise/README.md).

## Run

On [Linux](../README.md#linux), run `bash run.sh` from the repository root. The extras are `bash run.sh proof`, `bash run.sh live`
and `bash run.sh physics`. Use `bash run.sh physics window` with SDL2 for the interactive tanks. The PowerShell scripts below are Windows tools.

On Windows, from the repository root in PowerShell or cmd:

```
run.cmd                           detect, build, run the kernel checks and rates
5070-12gb\proof.cmd               verification demo (below); log in build\5070-12gb\demo\proof_log.txt
live.cmd [kernel] [seconds] [refresh_ms]    watch the card under load through nvidia-smi
physics.cmd [bench]                        physics exercise
```

Each of the three scripts runs the root `run.cmd build` first, so they work from a fresh clone. They can also be started by double-click.

### proof.cmd

Answers the questions a skeptic would ask of the check. It runs `demo\run_proof.ps1`, which calls `proof.exe` and `nvidia-smi`:

- `info`: the card as the driver reports it (name, driver, SM count, clocks).
- `verify`: every output of the full timed size (16384 x 2048 x 2048) is checked, not a small sample. The output buffer is filled with NaN before every timed launch and
  every launch's result is verified, so a launch that did nothing or reused an old result fails. Two deliberate sabotages must be caught exactly: dispatching half the
  workgroups must fail exactly half the outputs, and changing one element of W must change exactly the outputs it feeds, by exactly the predicted amount.
- `scale`: time must follow the amount of work.
- `sustain`: a sustained load while `nvidia-smi` samples utilization, SM clock, power and temperature.
- It also counts the arithmetic in the module's disassembly (cooperative-matrix multiply-adds against everything else) and compares the measured rate with the FP32
  throughput the shader cores could deliver at the card's clock (SM count x 128 FP32 lanes x 2 FLOP x clock; the script also prints a more generous bound with packed half2).

The final line is a verdict that reads ALL PASS or lists the failures. The comparison is an estimate from the card's specification and the driver's reported clock,
not a hardware counter: a rate far above the FP32 bound indicates the tensor cores did the work.

Requirements beyond the root ones: `nvidia-smi` (ships with the driver), and a device-local host-visible memory type (resizable BAR), which `proof.exe`
needs and reports if absent.

### live.cmd

`live.cmd [kernel] [seconds] [refresh_ms]` runs a sustained load of one kernel and redraws a dashboard in the console (utilization, SM clock, power, temperature,
memory, a utilization history, and the process row `nvidia-smi` shows for `proof.exe`) while idle, under load and during cooldown. Defaults: kernel
`fp8_w128x64x128e`, 20 seconds, a sample every 500 ms. For example `live.cmd f16_w128x64x64e 30 250`. Ctrl+C stops it.

### Physics exercise

`physics_exercise\run_physics.cmd` prints GPU-timestamped numbers, then opens a window with the same wave tank twice, one side on the shader cores and one on the
tensor cores. `run_physics.cmd bench` stops after the numbers. See [physics_exercise/README.md](physics_exercise/README.md).

![the physics window](physics_exercise/screenshot.png)

## Contents of `demo\`

| file | what |
|---|---|
| `proof.cpp` | `proof.exe`. Modes: `info`, `verify <kernel> [reps]`, `scale <kernel>`, `sustain <kernel> <seconds>`, `quick <kernel> [M N K]` (a fast check and rate), `peak [seconds]` (see `gen_peak.py`); `stats <kernel...>` prints driver statistics. Reuses `tc_gemm.cpp`'s device setup. |
| `run_proof.ps1` | The script behind `proof.cmd`. |
| `live_smi.ps1` | The script behind `live.cmd`. |
| `gen_peak.py` | Emits modules whose only work is back-to-back cooperative-matrix multiply-adds with independent accumulators (no shared memory, no barriers, no global traffic in the loop), for fp8 and f16 with f16 or f32 accumulators. They measure what the tensor path delivers with nothing else in the way; `proof.exe peak` runs them. Built by CMake. |
| `sweep.py`, `sweep.ps1` | Emit many tile variants from `spirv/gen_tc_wide.py` into `build\5070-12gb\bin`, then check and rate each and print a table sorted by median TFLOP/s. Run `sweep.ps1 [-Filter regex] [-Size "M N K"] [-Reps n]` after a build. It looks for Python at the default per-user install path; edit the line at its top if yours differs. |
| `gen_cm2.py` | Experimental. Emits an fp8 GEMM on workgroup-scope cooperative matrices (`SPV_NV_cooperative_matrix2` with tensor addressing). Needs a driver that exposes `VK_NV_cooperative_matrix2` with workgroup scope, flexible dimensions and tensor addressing; `proof.exe` enables it when present. Not built automatically; run it by hand. |

## Notes

- The 5070 folder has its own `CMakeLists.txt`, included by the root one when the 5070 is selected.
- To force this variant on another machine, set `GPU_VARIANT=5070-12gb` before `run.cmd` (see the root README).
- More: [../docs/how-it-works.md](../docs/how-it-works.md), [../docs/tile-sweep.md](../docs/tile-sweep.md) (the tile experiments were run on the 5060 Ti).
