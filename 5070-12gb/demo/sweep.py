#!/usr/bin/env python3
"""sweep.py -- emit the tile variants gen_tc_wide.build_gemm can make into build\\5070-12gb\\bin\\ and list their kind names (one a line) for tc_gemm.exe."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, "..", "..")); sys.pycache_prefix = os.path.join(ROOT, "build", "pycache"); sys.path.insert(0, os.path.join(ROOT, "spirv"))
from gen_tc_wide import build_gemm, name_of
out = os.path.join(ROOT, "build", "5070-12gb", "bin"); os.makedirs(out, exist_ok=True)
V = []
for fmt, BK in (("fp8", 128), ("fp8", 64), ("f16", 64), ("f16", 32)):
    for (BM, BN, WM, WN) in ((128, 64, 4, 2), (64, 128, 2, 4), (128, 128, 4, 2), (128, 128, 2, 4), (256, 64, 4, 2), (256, 64, 8, 1), (64, 256, 1, 8),
                             (256, 128, 4, 2), (128, 256, 2, 4), (64, 64, 4, 2), (192, 64, 4, 2), (64, 192, 2, 4), (96, 64, 2, 4)):
        for epi in ("staged", "store"):
            try:
                m = build_gemm(fmt, BM, BN, BK, WM, WN, epi=epi)
            except AssertionError:
                continue
            n = name_of(fmt, BM, BN, BK, epi=epi) + "_s%dx%d" % (WM, WN)
            m.write(os.path.join(out, "tc_gemm_" + n[len("tc_gemm_"):] + ".spv")); V.append(n[len("tc_gemm_"):])
print("\n".join(V))
