#!/usr/bin/env bash
# Linux entry point. Run from any directory with bash /path/to/run.sh.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash run.sh [command] [arguments]
  all [M N K]              Probe, check five kernels, then benchmark them (default).
                           Optional dimensions apply to the checks only.
  probe                    List Vulkan devices and matrix shapes without running kernels.
  build                    Build the detected or forced profile only.
  check|rate|stats [args]  Run one tc_gemm command, e.g. check fp8 256 256 1024.

5070-12gb extras
  proof [mode ...]         Verification suite, or one mode such as info, quick or peak.
  live [kernel [s [ms]]]   Stream nvidia-smi while running a kernel (20 s, 500 ms).
  physics [bench [N [steps]] | window [N] | shot file.bmp [N [frames]]]
                           Defaults to a headless benchmark. Window and shot need SDL2.

TC_DEVICE selects a Vulkan device index. GPU_VARIANT selects a build profile
(5060-16gb or 5070-12gb), including for builds on machines without a GPU.
EOF
}

fail() { printf '[run] %s\n' "$*" >&2; exit 2; }
mode=${1:-all}
if (( $# )); then shift; fi
case "$mode" in
    -h|--help|help) usage; exit 0 ;;
    probe|build) (( $# == 0 )) || fail "$mode takes no arguments" ;;
    all) (( $# == 0 || $# == 3 )) || fail 'Expected all [M N K]' ;;
    check|rate|stats|proof|physics|live) ;;
    *) usage >&2; fail "Unknown command '$mode'" ;;
esac

[[ $(uname -s) == Linux ]] || fail 'This launcher needs Linux. On Windows use run.cmd.'
command -v cmake >/dev/null || fail 'Install CMake 3.20 or later, a C++17 compiler and Make or Ninja.'
if [[ -z ${CMAKE_GENERATOR:-} ]] && ! command -v make >/dev/null; then
    command -v ninja >/dev/null || fail 'Install Make or Ninja to build the C++ tools.'
    export CMAKE_GENERATOR=Ninja
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cache="$root/build/cmake-linux"

if [[ $mode == probe ]]; then
    probe="$root/build/probe-linux"
    cmake -S "$root" -B "$probe" -DCMAKE_BUILD_TYPE=Release -DTC_PROBE_ONLY=ON
    cmake --build "$probe" --config Release --target vkprobe
    exec "$probe/vkprobe"
fi

# Always pass the override, including an empty value, to clear stale CMake caches.
cmake -S "$root" -B "$cache" -DCMAKE_BUILD_TYPE=Release -DTC_PROBE_ONLY=OFF \
    "-DGPU_VARIANT=${GPU_VARIANT:-}"
read -r variant < "$cache/variant.txt"
out="$root/build/$variant"
echo "[run] GPU folder: $variant"
case "$mode" in
    proof|physics|live)
        [[ $variant == 5070-12gb ]] || fail "$mode needs the 5070-12gb profile. To try it, use GPU_VARIANT=5070-12gb bash run.sh $mode"
        ;;
esac
cmake --build "$cache" --config Release --parallel

gemm="$out/tc_gemm"
proof="$out/demo/proof"
physics="$out/physics_exercise/physics"
kernels=(fp8 fp8_w128x64x128e f16_w128x64x64e f16_fast f16)
case "$mode" in
    build) echo "[run] Built $out" ;;
    all)
        "$out/vkprobe"
        for kernel in "${kernels[@]}"; do "$gemm" check "$kernel" "$@"; done
        for kernel in "${kernels[@]}"; do "$gemm" rate "$kernel"; done
        ;;
    check|rate|stats) exec "$gemm" "$mode" "$@" ;;
    physics)
        case "${1:-bench}" in
            bench)
                (( $# <= 3 )) || fail 'Expected physics bench [N [steps]]'
                exec "$physics" bench "${2:-2048}" "${3:-512}"
                ;;
            window) shift ;;
            shot) ;;
            *) fail 'Use physics bench, physics window or physics shot.' ;;
        esac
        exec "$physics" "$@"
        ;;
    proof)
        if (( $# )); then exec "$proof" "$@"; fi
        "$proof" info
        for kernel in fp8_w128x64x128e f16_w128x64x64e fp8 f16; do "$proof" verify "$kernel"; done
        "$proof" scale fp8_w128x64x128e
        exec "$proof" sustain fp8_w128x64x128e 10
        ;;
    live)
        command -v nvidia-smi >/dev/null || fail 'live needs nvidia-smi from the NVIDIA driver.'
        interval=${3:-500}
        (( $# <= 3 )) && [[ $interval =~ ^[1-9][0-9]*$ ]] || fail 'Expected live [kernel [seconds [positive refresh_ms]]]'
        # Display every GPU. The NVIDIA and Vulkan device indices can differ.
        query=index,name,utilization.gpu,clocks.sm,power.draw,temperature.gpu,memory.used
        nvidia-smi --query-gpu="$query" --format=csv
        nvidia-smi --query-gpu="$query" --format=csv,noheader -lms "$interval" &
        monitor=$!
        trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
        "$proof" sustain "${1:-fp8_w128x64x128e}" "${2:-20}"
        ;;
esac
