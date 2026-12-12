#!/usr/bin/env python3
r"""make_modules.py <folder> -- writes the seven SPIR-V modules the runner dispatches, from our own emitters (spirv\), and their disassembly.

    python make_modules.py 5070-12gb     (or 5060-16gb; normally run by CMake)

    build\<folder>\bin\tc_pack.spv                      f32 features -> fp8 e4m3 (v = x * inv, clamped to +-448)
    build\<folder>\bin\tc_gemm_fp8.spv                  the fp8 cooperative-matrix GEMM: a 128 x 128 output tile per workgroup (8 subgroups of 32 lanes),
                                                        shared-memory slabs of 128 of K, OpCooperativeMatrixMulAddKHR on 16 x 16 x 32 fp8 tiles with an
                                                        f16 accumulator per 128-K block, the blocks summed in f32; epilogue out = fma(acc, os, bias),
                                                        f32 out (mode 1) or relu -> fp8 out (mode 0)
    build\<folder>\bin\tc_gemm_f16.spv                  the fp16 GEMM (spirv\gen_tc16.py): 16 x 16 x 16 f16 tiles with f32 accumulators
    build\<folder>\bin\tc_gemm_f16_fast.spv             the same loop with the fp8 kernel's f16 block accumulators folded into f32 per block
    build\<folder>\bin\tc_gemm_fp8_w128x64x128e.spv     the fastest fp8: a narrow 128 x 64 tile (two workgroups per SM), staged epilogue
    build\<folder>\bin\tc_gemm_f16_w128x64x64e.spv      the fastest fp16: the same tile (spirv\gen_tc_wide.py)
    build\<folder>\bin\tc_gemm_f16_plain.spv            the same product without staging: every tile loaded straight from the buffers
    build\<folder>\dis\*.txt                            our own disassembly of each module (spirv\spv.py)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) != 2:
    sys.exit("usage: make_modules.py <folder>   (e.g. 5070-12gb)")
FOLDER = sys.argv[1]
sys.pycache_prefix = os.path.join(HERE, "build", "pycache")   # keep __pycache__ out of the source tree
sys.path.insert(0, os.path.join(HERE, "spirv"))
OUT = os.path.join(HERE, "build", FOLDER)
from spv import disassemble
import gen_spirv, gen_tc16, gen_tc_wide

MODULES = (
    ("tc_pack", gen_spirv.build_pack),
    ("tc_gemm_fp8", gen_spirv.build_gemm),
    ("tc_gemm_f16", gen_tc16.build_gemm_f16),
    ("tc_gemm_f16_fast", gen_tc16.build_gemm_f16_fast),
    ("tc_gemm_f16_plain", gen_tc16.build_gemm_f16_plain),
    ("tc_gemm_fp8_w128x64x128e", lambda: gen_tc_wide.build_gemm("fp8", 128, 64, 128, 4, 2, epi="staged")),
    ("tc_gemm_f16_w128x64x64e", lambda: gen_tc_wide.build_gemm("f16", 128, 64, 64, 4, 2, epi="staged")),
)

def main():
    out = os.path.join(OUT, "bin"); dis = os.path.join(OUT, "dis")
    os.makedirs(out, exist_ok=True); os.makedirs(dis, exist_ok=True)
    for name, fn in MODULES:
        m = fn(); p = os.path.join(out, name + ".spv"); tmp = p + ".tmp"; n = m.write(tmp); os.replace(tmp, p)
        with open(p, "rb") as f: disassemble(f.read(), os.path.join(dis, name + ".txt"))
        with open(os.path.join(dis, name + ".txt"), encoding="utf-8") as f: text = f.read()
        print("%s: %d words -> %s; cooperative-matrix instructions: %d MulAdd, %d loads, %d stores; disassembly in build\\%s\\dis\\%s.txt" % (
            name, n, p, text.count("OpCooperativeMatrixMulAddKHR"), text.count("OpCooperativeMatrixLoadKHR"), text.count("OpCooperativeMatrixStoreKHR"), FOLDER, name))

if __name__ == "__main__":
    main()
