#!/usr/bin/env python3
r"""make_modules.py -- THE TENSOR-CORE PATH, STANDALONE (2026-12-10): writes the two SPIR-V modules the runner dispatches, from OUR emitter.

    python make_modules.py            -> bin\tc_pack.spv      f32 features -> fp8 e4m3 (v = x * inv, clamped to +-448)
                                         bin\tc_gemm_fp8.spv  the fp8 cooperative-matrix GEMM: a 128 x 128 output tile per workgroup
                                                              (8 subgroups of 32 lanes), shared-memory slabs of 128 of K, the tensor-core
                                                              instruction OpCooperativeMatrixMulAddKHR on 16 x 16 x 32 fp8 tiles with an f16
                                                              accumulator per 128-K block, the blocks summed in f32; epilogue
                                                              out = fma(acc, os, bias), f32 out (mode 1) or relu -> fp8 out (mode 0)
                                         dis\*.txt            our own disassembly of each module (spirv\spv.py)

No GLSL, no glslang, no SDK: spirv\gen_spirv.py builds the modules instruction by instruction on spirv\spv.py, whose opcodes and
enumerants come from the published SPIR-V grammar (third_party\SPIRV-Headers, Khronos).  These are the same builders that emitted the
gated modules coder_pack.spv and coder_gemm_fast4.spv of the GPU OS (byte-identical to them when the environment is clean).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "spirv"))
os.environ.pop("GEN_SPIRV_EW_COST", None); os.environ.pop("VKW_WIN_GB", None)   # the plain modules: no cost hooks, the 2 GB window arithmetic unused (no windows)
from spv import disassemble
import gen_spirv

def main():
    out = os.path.join(HERE, "bin"); dis = os.path.join(HERE, "dis"); os.makedirs(out, exist_ok=True); os.makedirs(dis, exist_ok=True)
    for name, fn in (("tc_pack", gen_spirv.build_pack), ("tc_gemm_fp8", gen_spirv.build_gemm)):
        m = fn(); p = os.path.join(out, name + ".spv"); tmp = p + ".tmp"; n = m.write(tmp); os.replace(tmp, p)
        disassemble(open(p, "rb").read(), os.path.join(dis, name + ".txt"))
        text = open(os.path.join(dis, name + ".txt"), encoding="utf-8").read()
        print("%s: %d words -> %s; cooperative-matrix instructions: %d MulAdd, %d loads, %d stores; the disassembly in dis\\%s.txt" % (
            name, n, p, text.count("OpCooperativeMatrixMulAddKHR"), text.count("OpCooperativeMatrixLoadKHR"), text.count("OpCooperativeMatrixStoreKHR"), name))

if __name__ == "__main__":
    main()
