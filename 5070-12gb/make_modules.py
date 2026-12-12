#!/usr/bin/env python3
r"""make_modules.py -- THE TENSOR-CORE PATH, STANDALONE (2026-12-10): writes the two SPIR-V modules the runner dispatches, from OUR emitter.

    python make_modules.py            -> build\bin\tc_pack.spv      f32 features -> fp8 e4m3 (v = x * inv, clamped to +-448)
                                         bin\tc_gemm_fp8.spv  the fp8 cooperative-matrix GEMM: a 128 x 128 output tile per workgroup
                                                              (8 subgroups of 32 lanes), shared-memory slabs of 128 of K, the tensor-core
                                                              instruction OpCooperativeMatrixMulAddKHR on 16 x 16 x 32 fp8 tiles with an f16
                                                              accumulator per 128-K block, the blocks summed in f32; epilogue
                                                              out = fma(acc, os, bias), f32 out (mode 1) or relu -> fp8 out (mode 0)
                                         bin\tc_gemm_f16.spv  the fp16 cooperative-matrix GEMM (spirv\gen_tc16.py): 16 x 16 x 16 f16 tiles with f32 accumulators,
                                                              the fp8 kernel's staged slab loop (shared memory, a prefetch), out = acc * os + bias in f32
                                         bin\tc_gemm_f16_fast.spv  the same loop with the fp8 kernel's f16 BLOCK accumulators folded into f32 per block
                                         bin\tc_gemm_fp8_w128x64x128e.spv  THE FASTEST fp8: the narrow 128 x 64 tile (two workgroups an SM) with the staged
                                         bin\tc_gemm_f16_w128x64x64e.spv   epilogue, and THE FASTEST fp16, the same tile (spirv\gen_tc_wide.py, 2026-12-10 night)
                                         bin\tc_gemm_f16_plain.spv  the same product without staging: every tile loaded straight from the buffers (the readable one)
                                         build\dis\*.txt      our own disassembly of each module (spirv\spv.py)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.pycache_prefix = os.path.join(HERE, "..", "build", "pycache")   # keep __pycache__ out of the source tree
sys.path.insert(0, os.path.join(HERE, "..", "spirv"))   # the emitters are shared by both cards
OUT = os.path.join(HERE, "..", "build", os.path.basename(HERE))   # build\<this folder>\ at the repository root
os.environ.pop("GEN_SPIRV_EW_COST", None); os.environ.pop("VKW_WIN_GB", None)   # the plain modules: no cost hooks, the 2 GB window arithmetic unused (no windows)
from spv import disassemble
import gen_spirv, gen_tc16, gen_tc_wide

def main():
    out = os.path.join(OUT, "bin"); dis = os.path.join(OUT, "dis"); os.makedirs(out, exist_ok=True); os.makedirs(dis, exist_ok=True)
    for name, fn in (("tc_pack", gen_spirv.build_pack), ("tc_gemm_fp8", gen_spirv.build_gemm), ("tc_gemm_f16", gen_tc16.build_gemm_f16), ("tc_gemm_f16_fast", gen_tc16.build_gemm_f16_fast), ("tc_gemm_f16_plain", gen_tc16.build_gemm_f16_plain),
                     ("tc_gemm_fp8_w128x64x128e", lambda: gen_tc_wide.build_gemm("fp8", 128, 64, 128, 4, 2, epi="staged")),
                     ("tc_gemm_f16_w128x64x64e", lambda: gen_tc_wide.build_gemm("f16", 128, 64, 64, 4, 2, epi="staged"))):   # the seven modules
        m = fn(); p = os.path.join(out, name + ".spv"); tmp = p + ".tmp"; n = m.write(tmp); os.replace(tmp, p)
        disassemble(open(p, "rb").read(), os.path.join(dis, name + ".txt"))
        text = open(os.path.join(dis, name + ".txt"), encoding="utf-8").read()
        print("%s: %d words -> %s; cooperative-matrix instructions: %d MulAdd, %d loads, %d stores; the disassembly in build\\dis\\%s.txt" % (
            name, n, p, text.count("OpCooperativeMatrixMulAddKHR"), text.count("OpCooperativeMatrixLoadKHR"), text.count("OpCooperativeMatrixStoreKHR"), name))

if __name__ == "__main__":
    main()
