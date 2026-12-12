#!/usr/bin/env python3
r"""gen_peak.py -- the tensor-core ceiling of the card, measured: a module whose ONLY work is OpCooperativeMatrixMulAddKHR.

Each subgroup loads one A and one B tile from the buffer once (so the driver cannot fold them), then loops `iters` (push constant 2, the K slot)
times issuing NACC independent MulAdds into NACC accumulators (independent chains, so the tensor pipe never waits on its own result).
At the end the accumulators are summed and stored, so nothing is dead code.  No shared memory, no barriers, no global traffic in the loop:
the rate it measures is what the tensor cores themselves deliver on this card at this clock.

Modules: tc_peak_<fmt>_<acc>.spv for fmt in fp8 (16x16x32 e4m3) / f16 (16x16x16), acc in f16 / f32.
FLOP per dispatch = groups * 8 subgroups * iters * NACC * 2 * 16 * 16 * KT.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, "..", "..")); sys.pycache_prefix = os.path.join(ROOT, "build", "pycache"); sys.path.insert(0, os.path.join(ROOT, "spirv"))
from gen_spirv import E

NACC = 8

def build_peak(fmt, acc):
    if fmt == "fp8":
        caps = ["Shader", "Float16", "GroupNonUniform", "Float8EXT", "Float8CooperativeMatrixEXT", "VulkanMemoryModel", "CooperativeMatrixKHR"]; exts = ["SPV_EXT_float8", "SPV_KHR_cooperative_matrix"]
    else:
        caps = ["Shader", "Float16", "GroupNonUniform", "VulkanMemoryModel", "CooperativeMatrixKHR"]; exts = ["SPV_KHR_cooperative_matrix"]
    e = E((256, 1, 1), caps, exts)
    sgid = e.builtin("SubgroupId", e.u32); wgid = e.builtin("WorkgroupId", e.uvec3)
    pc = e.push_block([e.u32, e.u32, e.u32, e.u32, e.f32, e.f32, e.u32, e.u32])
    A = e.buffer(0, e.uvec4, 16, "A"); W = e.buffer(1, e.uvec4, 16, "W"); O32 = e.buffer(4, e.vec4, 16, "O32")
    ACC32 = e.coopmat(e.f32, 16, 16, 2); ACC16 = e.coopmat(e.f16, 16, 16, 2)
    if fmt == "fp8": MA = e.coopmat(e.f8, 16, 32, 0); MB = e.coopmat(e.f8, 32, 16, 1)
    else: MA = e.coopmat(e.f16, 16, 16, 0); MB = e.coopmat(e.f16, 16, 16, 1)
    T = ACC16 if acc == "f16" else ACC32
    pSB4 = e.ptr("StorageBuffer", e.uvec4); pSBv = e.ptr("StorageBuffer", e.vec4); pPCu = e.ptr("PushConstant", e.u32); pIn = e.ptr("Input", e.u32)
    e.begin()
    sg = e.load(e.u32, sgid); wg = e.load(e.u32, e.ac(pIn, wgid, e.cu(0)))
    iters = e.load(e.u32, e.ac(pPCu, pc, e.ci(2)))
    # each subgroup reads its own 512 B of A and of W (row-major A, column-major B, 32 bytes = 2 uvec4 a row/column)
    off = e.mul(e.band(sg, e.cu(7)), e.cu(32))
    ma = e.cm_load(MA, e.ac(pSB4, A, e.ci(0), off), False, e.cu(2))
    mb = e.cm_load(MB, e.ac(pSB4, W, e.ci(0), off), True, e.cu(2))
    z = e.cmat0(T, e.ch0() if acc == "f16" else e.cf(0.0))
    accs = [e.var(T, z) for _ in range(NACC)]
    for v in accs: e.set(v, z)
    i = e.var(e.u32); e.set(i, e.cu(0))
    def body():
        for v in accs: e.set(v, e.cm_muladd(T, ma, mb, e.get(T, v)))
    e.loop(lambda: e.ult(e.get(e.u32, i), iters), body, lambda: e.set(i, e.add(e.get(e.u32, i), e.cu(1))))
    s = e.get(T, accs[0]) if acc == "f32" else e.fconv(ACC32, e.get(T, accs[0]))
    for v in accs[1:]: s = e.fadd(ACC32, s, e.get(T, v) if acc == "f32" else e.fconv(ACC32, e.get(T, v)))
    o = e.mul(e.add(e.mul(wg, e.cu(8)), sg), e.cu(64))                       # 16 x 16 f32 = 64 vec4 a subgroup
    e.cm_store(e.ac(pSBv, O32, e.ci(0), o), s, False, e.cu(4))
    e.finish(); return e.m

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "5070-12gb", "bin"); os.makedirs(out, exist_ok=True)
    for fmt in ("fp8", "f16"):
        for acc in ("f16", "f32"):
            p = os.path.join(out, "tc_peak_%s_%s.spv" % (fmt, acc)); n = build_peak(fmt, acc).write(p); print("tc_peak_%s_%s: %d words -> %s" % (fmt, acc, n, p))
