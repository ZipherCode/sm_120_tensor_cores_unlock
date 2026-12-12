#!/usr/bin/env python3
r"""gen_cm2.py -- the fp8 GEMM on WORKGROUP-scope cooperative matrices (SPV_NV_cooperative_matrix2 + SPV_NV_tensor_addressing).

The subgroup kernels (gen_tc_wide.py) stage A and W through shared memory by hand and issue 16x16x32 MulAdds per subgroup.  Here the whole
workgroup (256 invocations) owns one BM x BN output tile as ONE matrix: per slab of BK the A tile (BM x BK) and the W tile (as B, BK x BN, through a
transposing tensor view) are loaded straight from the buffers by OpCooperativeMatrixLoadTensorNV, multiplied by ONE OpCooperativeMatrixMulAddKHR
into an f16 slab accumulator, and folded into the f32 accumulator (the same precision scheme as every fp8 kernel here: f16 sums per slab of BK).
The driver builds the staging, the shared-memory layout and the pipelining itself.  The epilogue: out = acc * os + bias (bias loaded as a
matrix with row stride 0), stored by OpCooperativeMatrixStoreTensorNV.  Bindings and push constants as the fp8 kernels; dispatch (N/BN, M/BM).
Needs the device feature VkPhysicalDeviceCooperativeMatrix2FeaturesNV (workgroup scope, flexible dimensions, tensor addressing).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.pycache_prefix = os.path.join(ROOT, "build", "pycache"); sys.path.insert(0, os.path.join(ROOT, "spirv"))
from gen_spirv import E

def build_cm2(BM, BN, BK, fold=1, kn=False, fmt="fp8", unroll=1):
    """kn: W is given as K x N row-major (pre-transposed), so B loads with no view"""
    if fmt == "fp8":
        caps = ["Shader", "Float16", "Float8EXT", "Float8CooperativeMatrixEXT", "VulkanMemoryModel", "CooperativeMatrixKHR", "StorageBuffer8BitAccess",
                "TensorAddressingNV", "CooperativeMatrixTensorAddressingNV"]
        exts = ["SPV_EXT_float8", "SPV_KHR_cooperative_matrix", "SPV_KHR_8bit_storage", "SPV_NV_cooperative_matrix2", "SPV_NV_tensor_addressing"]
    else:
        caps = ["Shader", "Float16", "VulkanMemoryModel", "CooperativeMatrixKHR", "StorageBuffer16BitAccess", "TensorAddressingNV", "CooperativeMatrixTensorAddressingNV"]
        exts = ["SPV_KHR_cooperative_matrix", "SPV_KHR_16bit_storage", "SPV_NV_cooperative_matrix2", "SPV_NV_tensor_addressing"]
    e = E((256, 1, 1), caps, exts); m = e.m
    wgid = e.builtin("WorkgroupId", e.uvec3)
    pc = e.push_block([e.u32, e.u32, e.u32, e.u32, e.f32, e.f32, e.u32, e.u32])
    ET = e.f8 if fmt == "fp8" else e.f16; A = e.buffer(0, ET, 1 if fmt == "fp8" else 2, "A"); W = e.buffer(1, ET, 1 if fmt == "fp8" else 2, "W"); Bias = e.buffer(2, e.f32, 4, "Bias"); O32 = e.buffer(4, e.f32, 4, "O32")
    WG = e.cu(2)                                                     # Scope Workgroup
    def wmat(comp, r, c, use): return m.type("OpTypeCooperativeMatrixKHR", comp, WG, e.cu(r), e.cu(c), e.cu(use))
    MA = wmat(ET, BM, BK, 0); MB = wmat(ET, BK, BN, 1); A16 = wmat(e.f16, BM, BN, 2); ACC = wmat(e.f32, BM, BN, 2)
    TL = m.type("OpTypeTensorLayoutNV", e.cu(2), e.cu(0))            # 2 dimensions, clamp mode Undefined (M, N, K are multiples of the tile)
    fls = m.type("OpConstantFalse", e.bool) if False else m.ins(m.types, "OpConstantFalse", result=True, result_type=e.bool)
    TV = m.type("OpTypeTensorViewNV", e.cu(2), fls, e.cu(1), e.cu(0))  # the transposing view: matrix (row, col) -> tensor (dim 1, dim 0)
    pf8 = e.ptr("StorageBuffer", ET); pf32 = e.ptr("StorageBuffer", e.f32); pPCu = e.ptr("PushConstant", e.u32); pPCf = e.ptr("PushConstant", e.f32); pIn = e.ptr("Input", e.u32)
    zA = e.cmat0(MA, m.const(ET, 0)); zB = e.cmat0(MB, m.const(ET, 0)); z16 = e.cmat0(A16, e.ch0()); z32 = e.cmat0(ACC, e.cf(0.0))
    e.begin()
    col0 = e.mul(e.load(e.u32, e.ac(pIn, wgid, e.cu(0))), e.cu(BN)); row0 = e.mul(e.load(e.u32, e.ac(pIn, wgid, e.cu(1))), e.cu(BM))
    M = e.load(e.u32, e.ac(pPCu, pc, e.ci(0))); N = e.load(e.u32, e.ac(pPCu, pc, e.ci(1))); K = e.load(e.u32, e.ac(pPCu, pc, e.ci(2))); os_ = e.load(e.f32, e.ac(pPCf, pc, e.ci(4)))
    lA = e.ins("OpTensorLayoutSetDimensionNV", e.ins("OpCreateTensorLayoutNV", rt=TL), M, K, rt=TL)
    lW = e.ins("OpTensorLayoutSetDimensionNV", e.ins("OpCreateTensorLayoutNV", rt=TL), *((K, N) if kn else (N, K)), rt=TL)
    tv = e.ins("OpCreateTensorViewNV", rt=TV)
    pA = e.ac(pf8, A, e.ci(0), e.cu(0)); pW = e.ac(pf8, W, e.ci(0), e.cu(0))
    acc = e.var(ACC); e.set(acc, z32); a16 = e.var(A16); e.set(a16, z16)
    kb = e.var(e.u32); e.set(kb, e.cu(0)); nf = e.var(e.u32); e.set(nf, e.cu(0))
    def body():
        k0 = e.get(e.u32, kb)
        if unroll > 1:   # all the unroll slabs' loads first (independent), then their MulAdds, then ONE fold: the f16 sums cover unroll * BK of K
            loads = []
            for u in range(unroll):
                k = e.add(k0, e.cu(u * BK))
                ma = e.ins("OpCooperativeMatrixLoadTensorNV", pA, zA, e.ins("OpTensorLayoutSliceNV", lA, row0, e.cu(BM), k, e.cu(BK), rt=TL), 2, 16, 0, rt=MA)
                if kn: mb = e.ins("OpCooperativeMatrixLoadTensorNV", pW, zB, e.ins("OpTensorLayoutSliceNV", lW, k, e.cu(BK), col0, e.cu(BN), rt=TL), 2, 16, 0, rt=MB)
                else: mb = e.ins("OpCooperativeMatrixLoadTensorNV", pW, zB, e.ins("OpTensorLayoutSliceNV", lW, col0, e.cu(BN), k, e.cu(BK), rt=TL), 2, 16, 1, tv, rt=MB)
                loads.append((ma, mb))
            s16 = z16
            for (ma, mb) in loads: s16 = e.cm_muladd(A16, ma, mb, s16)
            e.set(acc, e.fadd(ACC, e.get(ACC, acc), e.fconv(ACC, s16)))
            return
        k = k0
        ma = e.ins("OpCooperativeMatrixLoadTensorNV", pA, zA, e.ins("OpTensorLayoutSliceNV", lA, row0, e.cu(BM), k, e.cu(BK), rt=TL), 2, 16, 0, rt=MA)
        if kn: mb = e.ins("OpCooperativeMatrixLoadTensorNV", pW, zB, e.ins("OpTensorLayoutSliceNV", lW, k, e.cu(BK), col0, e.cu(BN), rt=TL), 2, 16, 0, rt=MB)
        else: mb = e.ins("OpCooperativeMatrixLoadTensorNV", pW, zB, e.ins("OpTensorLayoutSliceNV", lW, col0, e.cu(BN), k, e.cu(BK), rt=TL), 2, 16, 1, tv, rt=MB)
        e.set(a16, e.cm_muladd(A16, ma, mb, e.get(A16, a16)))
        if fold == 1:
            e.set(acc, e.fadd(ACC, e.get(ACC, acc), e.fconv(ACC, e.get(A16, a16)))); e.set(a16, z16)
        else:
            c = e.add(e.get(e.u32, nf), e.cu(1)); e.set(nf, c)
            t, mg = e.if_(e.ueq(e.band(c, e.cu(fold - 1)), e.cu(0)))
            e.set(acc, e.fadd(ACC, e.get(ACC, acc), e.fconv(ACC, e.get(A16, a16)))); e.set(a16, z16)
            e.branch(mg); e.start_block(mg)
    e.loop(lambda: e.ult(e.get(e.u32, kb), K), body, lambda: e.set(kb, e.add(e.get(e.u32, kb), e.cu(BK * unroll))))
    lB = e.ins("OpTensorLayoutSetStrideNV", e.ins("OpTensorLayoutSetDimensionNV", e.ins("OpCreateTensorLayoutNV", rt=TL), M, N, rt=TL), e.cu(0), e.cu(1), rt=TL)
    bm = e.ins("OpCooperativeMatrixLoadTensorNV", e.ac(pf32, Bias, e.ci(0), e.cu(0)), z32, e.ins("OpTensorLayoutSliceNV", lB, row0, e.cu(BM), col0, e.cu(BN), rt=TL), 2, 16, 0, rt=ACC)
    out = e.fadd(ACC, e.ins("OpMatrixTimesScalar", e.get(ACC, acc), os_, rt=ACC), bm)
    lO = e.ins("OpTensorLayoutSetDimensionNV", e.ins("OpCreateTensorLayoutNV", rt=TL), M, N, rt=TL)
    e.ins("OpCooperativeMatrixStoreTensorNV", e.ac(pf32, O32, e.ci(0), e.cu(0)), out, e.ins("OpTensorLayoutSliceNV", lO, row0, e.cu(BM), col0, e.cu(BN), rt=TL), 2, 16, 0)
    e.finish(); return e.m

def name_of(BM, BN, BK, fold=1, kn=False, fmt="fp8", unroll=1): return "%sc2a%s%s_w%dx%dx%d%s" % (fmt, "kn" if kn else "", "u%d" % unroll if unroll > 1 else "", BM, BN, BK, "" if fold == 1 else "f%d" % fold)

if __name__ == "__main__":
    out = os.path.join(ROOT, "build", "5070-12gb", "bin"); os.makedirs(out, exist_ok=True)
    cfgs = [tuple(map(int, a.split("x"))) for a in sys.argv[1:]] or [(128, 128, 128)]
    for c in cfgs:
        BM, BN, BK = c[:3]; fold = c[3] if len(c) > 3 else 1; kn = len(c) > 4 and c[4] == 1; fmt = "f16" if len(c) > 5 and c[5] == 16 else "fp8"; un = c[6] if len(c) > 6 else 1
        n = name_of(BM, BN, BK, fold, kn, fmt, un); build_cm2(BM, BN, BK, fold, kn, fmt, un).write(os.path.join(out, "tc_gemm_" + n + ".spv")); print(n)
