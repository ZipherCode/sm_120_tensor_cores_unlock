#!/usr/bin/env python3
r"""gen_tc16.py -- THE fp16 COOPERATIVE-MATRIX GEMMs for the tensor-core path (2026-12-10), written beside the fp8 one (gen_spirv.build_gemm) on the same builder.

    out[M x N] = (A[M x K] * W[N x K]^T) * os + bias[N]      f32 out; A and W are f16, row-major; M, N, K multiples of 128

THE TENSOR-CORE SHAPE: 16 x 16 x 16, f16 x f16 -> f32 (the card's table row "16x16 x16  f16 f16 f32 f32  subgroup").  Every k-step issues
OpCooperativeMatrixMulAddKHR on that shape straight into the f32 accumulators; the driver lowers it to the card's tensor-core instruction.

THE TILE (both kernels): one workgroup of 256 threads = 8 subgroups of 32 owns a 128 x 128 output tile (dispatch N/128 x M/128); subgroup sg owns
rows (sg >> 1) * 32 .. +32 and columns (sg & 1) * 64 .. +64 of it = 2 x 4 accumulator tiles of 16 x 16.  The buffers are viewed as uvec4 (8 halves a word).

build_gemm_f16()        THE FAST ONE, the fp8 kernel's loop with f16 slabs: per slab of 64 of K the 128 x 64 pieces of A and of W are staged in shared
                        memory (256 threads x 4 uvec4 each per matrix; padded rows of 9 uvec4 = 144 B so the tile loads hit no bank twice), the next
                        slab's pieces prefetched into registers while this one is multiplied (4 k-steps of 16 per slab, each 2 + 4 tile loads and 8
                        MulAdds per subgroup), a workgroup barrier around the swap.  36,864 B of shared memory, as the fp8 kernel.
build_gemm_f16_fast()   THE FASTEST ONE: build_gemm_f16's loop with the fp8 kernel's f16 BLOCK ACCUMULATORS: the MulAdds of a block of K accumulate
                        in f16 on the table row "16x16 x16  f16 f16 f16 f16" (on this card twice the rate of the f32-accumulate row) and the block's
                        sum is converted and added into the f32 accumulators once per block.  The integer dataset stays exact; the random one carries
                        each block's f16 rounding (the fp8 kernel's tolerance, 4 % / 0.5 % of max |ref|).
build_gemm_f16_plain()  THE READABLE ONE: no staging, every A and B tile loaded straight from the buffer; the same result, a lower rate.  Read it first.

THE EPILOGUE (both): the bias enters as a 16 x 16 matrix loaded from the bias row with a row stride of 0 (every row the same 16 values);
out = acc * os (OpMatrixTimesScalar) + bias (OpFAdd), stored row-major with OpCooperativeMatrixStoreKHR into the f32 output (vec4 view, row stride N / 4).

THE INTERFACE (the fp8 kernel's, so tc_gemm.cpp drives all of them the same way): bindings 0 A (f16 M x K), 1 W (f16 N x K), 2 bias (f32 N), 4 O32 (f32 M x N);
3 and 5 unused (not declared); push {u32 M, u32 N, u32 K, u32 mode, f32 os, f32 inv_next, u32 fmamode, u32 amax_word}: N, K and os are read; mode 1 (f32 out) only.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gen_spirv import E

CAPS = ["Shader", "Float16", "GroupNonUniform", "VulkanMemoryModel", "CooperativeMatrixKHR"]
EXTS = ["SPV_KHR_cooperative_matrix"]
BM, BN, BK, ROWV = 128, 128, 64, 9      # the tile, the slab (halves of K), the padded shared row in uvec4 (64 halves = 8 uvec4 + 1 pad)

class H:
    """the header both kernels share: builtins, the push block, the buffers, the matrix types, the pointer types, the tile's origin"""
    def __init__(self, e):
        self.lid = e.builtin("LocalInvocationId", e.uvec3); self.sgid = e.builtin("SubgroupId", e.u32); self.wgid = e.builtin("WorkgroupId", e.uvec3)
        self.pc = e.push_block([e.u32, e.u32, e.u32, e.u32, e.f32, e.f32, e.u32, e.u32])     # M N K mode os inv_next fmamode amax_word
        self.A = e.buffer(0, e.uvec4, 16, "A"); self.W = e.buffer(1, e.uvec4, 16, "W"); self.Bias = e.buffer(2, e.vec4, 16, "Bias"); self.O32 = e.buffer(4, e.vec4, 16, "O32")
        self.ACC = e.coopmat(e.f32, 16, 16, 2); self.MA = e.coopmat(e.f16, 16, 16, 0); self.MB = e.coopmat(e.f16, 16, 16, 1)
        self.pWG = e.ptr("Workgroup", e.uvec4); self.pSB4 = e.ptr("StorageBuffer", e.uvec4); self.pSBv = e.ptr("StorageBuffer", e.vec4)
        self.pPCu = e.ptr("PushConstant", e.u32); self.pPCf = e.ptr("PushConstant", e.f32); self.pIn = e.ptr("Input", e.u32)
    def start(self, e):
        """after e.begin(): the SSA values every kernel needs"""
        self.tid = e.load(e.u32, e.ac(self.pIn, self.lid, e.cu(0))); sg = e.load(e.u32, self.sgid); self.wm = e.shr(sg, e.cu(1)); self.wn = e.band(sg, e.cu(1))
        self.row0 = e.mul(e.load(e.u32, e.ac(self.pIn, self.wgid, e.cu(1))), e.cu(BM))     # the tile's origin: workgroup y = the row tile
        self.col0 = e.mul(e.load(e.u32, e.ac(self.pIn, self.wgid, e.cu(0))), e.cu(BN))     # workgroup x = the column tile
        self.N = e.load(e.u32, e.ac(self.pPCu, self.pc, e.ci(1))); self.K = e.load(e.u32, e.ac(self.pPCu, self.pc, e.ci(2))); self.os_ = e.load(e.f32, e.ac(self.pPCf, self.pc, e.ci(4)))
        self.K8 = e.shr(self.K, e.cu(3))                                                                  # the row stride of A and of W in uvec4
        zero = e.cmat0(self.ACC, e.cf(0.0))
        self.acc = {(im, jn): e.var(self.ACC, zero) for im in range(2) for jn in range(4)}
        for v in self.acc.values(): e.set(v, zero)                                                        # explicit (the rule learned on the fp8 kernel: never rely on a Function-variable initializer)
        self.srow = [e.add(e.add(self.row0, e.mul(self.wm, e.cu(32))), e.cu(im * 16)) for im in range(2)]   # this subgroup's tile rows
        self.scol = [e.add(e.add(self.col0, e.mul(self.wn, e.cu(64))), e.cu(jn * 16)) for jn in range(4)]   # and columns
    def epilogue(self, e):
        N4 = e.shr(self.N, e.cu(2))
        for jn in range(4):
            bm = e.cm_load(self.ACC, e.ac(self.pSBv, self.Bias, e.ci(0), e.shr(self.scol[jn], e.cu(2))), False, e.cu(0))   # the bias row as a matrix: row stride 0
            for im in range(2):
                v = e.fadd(self.ACC, e.ins("OpMatrixTimesScalar", e.get(self.ACC, self.acc[(im, jn)]), self.os_, rt=self.ACC), bm)
                e.cm_store(e.ac(self.pSBv, self.O32, e.ci(0), e.shr(e.add(e.mul(self.srow[im], self.N), self.scol[jn]), e.cu(2))), v, False, N4)

def _staged(e, h, As, Bs, acc_t, acc, before_steps=None, after_steps=None):
    """the fp8 kernel's slab loop in f16: slab 0 into shared memory, then per slab prefetch the next, run the 4 guarded k-steps of 16 with
    OpCooperativeMatrixMulAddKHR into acc (a dict (im, jn) -> variable of type acc_t), barrier, swap, barrier.  before_steps(kbv, more) and
    after_steps(kbv, more) are emitted around the k-steps (None = nothing: build_gemm_f16)."""
    tid, K, K8, wm, wn, row0, col0 = h.tid, h.K, h.K8, h.wm, h.wn, h.row0, h.col0
    pa = [e.var(e.uvec4) for _ in range(4)]; pb = [e.var(e.uvec4) for _ in range(4)]
    # the 4 pieces a thread stages per slab and matrix: cidx = tid + 256 i -> row r = cidx >> 3 (0..127), uvec4 column c = cidx & 7 (8 halves each)
    pieces = []
    for i in range(4):
        cidx = e.add(tid, e.cu(i * 256)); r = e.shr(cidx, e.cu(3)); c = e.band(cidx, e.cu(7))
        pieces.append((e.shl(c, e.cu(3)), e.add(e.mul(r, e.cu(ROWV)), c), e.mul(e.add(row0, r), K8), e.mul(e.add(col0, r), K8)))   # (kk halves, shared index, A row base, W row base)
    def gload(base, rowK8, gk):
        """the uvec4 of row base rowK8 at halves gk; zero beyond K"""
        v = e.var(e.uvec4); t, f, m2 = e.if_else(e.ult(gk, K))
        e.set(v, e.load(e.uvec4, e.ac(h.pSB4, base, e.ci(0), e.add(rowK8, e.shr(gk, e.cu(3)))))); e.branch(m2)
        e.start_block(f); e.set(v, e.cuvec4_0()); e.branch(m2)
        e.start_block(m2); return e.get(e.uvec4, v)
    for (kk, sidx, aK, wK) in pieces:                                                   # slab 0 straight into shared memory
        e.store(e.ac(h.pWG, As, sidx), gload(h.A, aK, kk)); e.store(e.ac(h.pWG, Bs, sidx), gload(h.W, wK, kk))
    e.barrier_workgroup()
    kb = e.var(e.u32); e.set(kb, e.cu(0))
    def body():
        kbv = e.get(e.u32, kb); more = e.ult(e.add(kbv, e.cu(BK)), K)
        t, merge = e.if_(more)                                                           # prefetch the next slab's pieces into registers
        for i, (kk, sidx, aK, wK) in enumerate(pieces):
            gk = e.add(e.add(kbv, e.cu(BK)), kk); e.set(pa[i], gload(h.A, aK, gk)); e.set(pb[i], gload(h.W, wK, gk))
        e.branch(merge); e.start_block(merge)
        if before_steps is not None: before_steps(kbv, more)
        kts = e.umin(e.cu(4), e.shr(e.sub(K, kbv), e.cu(4)))                             # the slab's k-steps of 16 (guarded: K may end inside the slab)
        for kt_ in range(4):
            tk_, mk_ = e.if_(e.ult(e.cu(kt_), kts))
            k2 = e.cu(2 * kt_)                                                           # the k-step's first uvec4 in the shared row
            ma = [e.cm_load(h.MA, e.ac(h.pWG, As, e.add(e.mul(e.add(e.mul(wm, e.cu(32)), e.cu(im * 16)), e.cu(ROWV)), k2)), False, e.cu(ROWV)) for im in range(2)]
            for jn in range(4):
                mb = e.cm_load(h.MB, e.ac(h.pWG, Bs, e.add(e.mul(e.add(e.mul(wn, e.cu(64)), e.cu(jn * 16)), e.cu(ROWV)), k2)), True, e.cu(ROWV))
                for im in range(2): e.set(acc[(im, jn)], e.cm_muladd(acc_t, ma[im], mb, e.get(acc_t, acc[(im, jn)])))
            e.branch(mk_); e.start_block(mk_)
        if after_steps is not None: after_steps(kbv, more)
        e.barrier_workgroup()
        t, merge = e.if_(more)                                                           # the prefetched slab into shared memory
        for i, (kk, sidx, aK, wK) in enumerate(pieces):
            e.store(e.ac(h.pWG, As, sidx), e.get(e.uvec4, pa[i])); e.store(e.ac(h.pWG, Bs, sidx), e.get(e.uvec4, pb[i]))
        e.barrier_workgroup(); e.branch(merge); e.start_block(merge)
    e.loop(lambda: e.ult(e.get(e.u32, kb), K), body, lambda: e.set(kb, e.add(e.get(e.u32, kb), e.cu(BK))))

def build_gemm_f16():
    e = E((256, 1, 1), CAPS, EXTS); h = H(e)
    As = e.shared(e.uvec4, BM * ROWV, "As"); Bs = e.shared(e.uvec4, BN * ROWV, "Bs")
    e.begin(); h.start(e)
    _staged(e, h, As, Bs, h.ACC, h.acc)                                                  # every MulAdd straight into the f32 accumulators
    h.epilogue(e); e.finish(); return e.m

def build_gemm_f16_fast():
    """the staged loop with f16 BLOCK ACCUMULATORS (the fp8 kernel's form): the 4 k-steps of a slab (64 of K) accumulate in f16 (the table row
    16x16x16 f16 f16 f16 f16), and the slab's sum is converted and added into the f32 accumulators once per slab.  The block is one slab:
    a two-slab block (128 of K, the fp8 kernel's) was measured slower (47.2 vs 57.7 TFLOP/s, 2026-12-10: the conditional zero and fold cost
    more than the fold they save) and less exact (0.055 % vs 0.040 % of max |ref|)."""
    e = E((256, 1, 1), CAPS, EXTS); h = H(e)
    A16 = e.coopmat(e.f16, 16, 16, 2)                                                    # the f16 accumulator type
    As = e.shared(e.uvec4, BM * ROWV, "As"); Bs = e.shared(e.uvec4, BN * ROWV, "Bs")
    e.begin(); h.start(e)
    z16 = e.cmat0(A16, e.ch0())
    a16 = {(im, jn): e.var(A16, z16) for im in range(2) for jn in range(4)}
    for v in a16.values(): e.set(v, z16)
    def zero16(kbv, more):                                                               # the slab's start: the f16 accumulators at zero
        for v in a16.values(): e.set(v, z16)
    def fold(kbv, more):                                                                 # the slab's end: f32 += f32(f16 slab sum)
        for k_ in h.acc: e.set(h.acc[k_], e.fadd(h.ACC, e.get(h.ACC, h.acc[k_]), e.fconv(h.ACC, e.get(A16, a16[k_]))))
    _staged(e, h, As, Bs, A16, a16, zero16, fold)
    h.epilogue(e); e.finish(); return e.m

def build_gemm_f16_plain():
    e = E((256, 1, 1), CAPS, EXTS); h = H(e)
    e.begin(); h.start(e)
    K, K8 = h.K, h.K8
    abase = [e.mul(h.srow[im], K8) for im in range(2)]                                   # uvec4 index of A's row
    wbase = [e.mul(h.scol[jn], K8) for jn in range(4)]                                   # uvec4 index of W's row = B's column
    k0 = e.var(e.u32); e.set(k0, e.cu(0))
    def body():
        k8 = e.shr(e.get(e.u32, k0), e.cu(3))
        ma = [e.cm_load(h.MA, e.ac(h.pSB4, h.A, e.ci(0), e.add(abase[im], k8)), False, K8) for im in range(2)]
        for jn in range(4):
            mb = e.cm_load(h.MB, e.ac(h.pSB4, h.W, e.ci(0), e.add(wbase[jn], k8)), True, K8)
            for im in range(2): e.set(h.acc[(im, jn)], e.cm_muladd(h.ACC, ma[im], mb, e.get(h.ACC, h.acc[(im, jn)])))
    e.loop(lambda: e.ult(e.get(e.u32, k0), K), body, lambda: e.set(k0, e.add(e.get(e.u32, k0), e.cu(16))))
    h.epilogue(e); e.finish(); return e.m

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "build", "bin")
    os.makedirs(out, exist_ok=True)
    for name, fn in (("tc_gemm_f16", build_gemm_f16), ("tc_gemm_f16_fast", build_gemm_f16_fast), ("tc_gemm_f16_plain", build_gemm_f16_plain)):
        p = os.path.join(out, name + ".spv"); n = fn().write(p); print("%s: %d words -> %s" % (name, n, p))
