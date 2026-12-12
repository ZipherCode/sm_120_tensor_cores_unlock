#!/usr/bin/env python3
r"""gen_tc_wide.py -- THE WIDE-TILE GEMMs (2026-12-10 night): the staged slab loop of the fp8 kernel (gen_spirv.emit_gemm_tile) and of the fast
fp16 one (gen_tc16.build_gemm_f16_fast) with a bigger output tile per workgroup, for fp8 and for f16, parametrized so every tile can be measured
on the card and the best one shipped.

WHY: at a 128 x 128 tile both staged kernels moved their operands from L2 into shared memory at the same ~1.1 TB/s in the streaming part
(the README, "Where the rate goes").  A BM x BN tile loads (BM + BN) / (BM * BN) bytes per multiply-add:
128 x 128 = 1/64, 256 x 128 = 1/85 (a quarter less traffic), 256 x 256 = 1/128 (half).  The 48 KB shared-memory limit bounds the slab:
(BM + BN) padded rows of (BK * es / 16 + 1) uvec4 must fit, so a 256 x 128 tile holds 64 of K in fp8 and 32 in f16 (two k-steps a slab).

build_gemm(fmt, BM, BN, BK, WM, WN): fmt "fp8" (16 x 16 x 32 e4m3 tiles) or "f16" (16 x 16 x 16); one workgroup of 256 threads = WM x WN subgroups,
each owning (BM / WM) x (BN / WN) of the tile = TM x TN accumulator tiles of 16 x 16; the k-steps of a slab accumulate in f16 (the f16 -> f16 table
rows) and the slab's sums are converted and added into the f32 accumulators at its end.  The slab loop: slab 0 straight into shared memory, then
per slab: prefetch the next slab's pieces into registers, the guarded k-steps, the fold, barrier, the swap, barrier.  The epilogue: out = acc * os
+ bias (a stride-0 bias matrix), f32 out, stored with OpCooperativeMatrixStoreKHR.  Interface: the fp8 kernel's bindings and push constants
(bindings 3 and 5 not declared), mode 1 (f32 out) only; dispatch (N / BN, M / BM, 1); M a multiple of BM, N of BN, K of 128.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gen_spirv import E

def build_gemm(fmt, BM, BN, BK, WM, WN, dbuf=False, epi="store"):
    """dbuf: two shared-memory slabs (double buffering): the next slab's pieces are loaded and stored straight into the other slab while this
    one is multiplied, and ONE workgroup barrier a slab replaces the two of the register-prefetch form (the loads still arrive before the
    stores, in registers the compiler holds); the two slabs must fit the 48 KB together.
    epi: "store" = every accumulator tile stored straight to the output with OpCooperativeMatrixStoreKHR (16 rows of 64 B each);
    "staged" = the fp8 kernel's epilogue: each subgroup writes its tiles in rounds of 16 x 32 f32 (2 KB) into its own region of the free
    shared memory, then its 32 lanes write the round out as 16 rows of 128 B, each row one coalesced segment of 8 lanes"""
    assert epi in ("store", "staged")
    es = 1 if fmt == "fp8" else 2                                   # bytes an element
    KT = 32 if fmt == "fp8" else 16                                 # the tensor shape's K
    assert fmt in ("fp8", "f16") and WM * WN == 8 and WN & (WN - 1) == 0
    assert BM % (16 * WM) == 0 and BN % (16 * WN) == 0 and BK % KT == 0
    TM, TN = BM // (16 * WM), BN // (16 * WN)                       # accumulator tiles a subgroup
    SM, SN = BM // WM, BN // WN                                     # the subgroup's rows and columns of the tile
    U = BK * es // 16; assert U & (U - 1) == 0; US = U.bit_length() - 1   # uvec4 of K a row (unpadded), a power of two
    ROWV = U + 1                                                    # the padded shared row in uvec4
    NSTEP = BK // KT; KSV = KT * es // 16; KTS = KT.bit_length() - 1      # k-steps a slab; uvec4 a k-step; log2 KT
    EPSS = 4 if es == 1 else 3                                      # log2 of the elements a uvec4 (16 fp8 / 8 halves)
    assert (BM * U) % 256 == 0 and (BN * U) % 256 == 0
    PA, PB = BM * U // 256, BN * U // 256                           # uvec4 pieces a thread stages per slab, A and W
    NB = 2 if dbuf else 1
    assert NB * (BM + BN) * ROWV * 16 <= 49152, "the 48 KB shared-memory limit"
    if fmt == "fp8":
        caps = ["Shader", "Float16", "GroupNonUniform", "Float8EXT", "Float8CooperativeMatrixEXT", "VulkanMemoryModel", "CooperativeMatrixKHR"]; exts = ["SPV_EXT_float8", "SPV_KHR_cooperative_matrix"]
    else:
        caps = ["Shader", "Float16", "GroupNonUniform", "VulkanMemoryModel", "CooperativeMatrixKHR"]; exts = ["SPV_KHR_cooperative_matrix"]
    e = E((256, 1, 1), caps, exts)
    lid = e.builtin("LocalInvocationId", e.uvec3); sgid = e.builtin("SubgroupId", e.u32); wgid = e.builtin("WorkgroupId", e.uvec3)
    lane_v = e.builtin("SubgroupLocalInvocationId", e.u32) if epi == "staged" else None            # the lane: the staged epilogue alone needs it
    pc = e.push_block([e.u32, e.u32, e.u32, e.u32, e.f32, e.f32, e.u32, e.u32])     # M N K mode os inv_next fmamode amax_word
    A = e.buffer(0, e.uvec4, 16, "A"); W = e.buffer(1, e.uvec4, 16, "W"); Bias = e.buffer(2, e.vec4, 16, "Bias"); O32 = e.buffer(4, e.vec4, 16, "O32")
    As = e.shared(e.uvec4, NB * BM * ROWV, "As"); Bs = e.shared(e.uvec4, NB * BN * ROWV, "Bs")     # NB slabs each
    ACC = e.coopmat(e.f32, 16, 16, 2); A16 = e.coopmat(e.f16, 16, 16, 2)
    if fmt == "fp8": MA = e.coopmat(e.f8, 16, 32, 0); MB = e.coopmat(e.f8, 32, 16, 1)
    else: MA = e.coopmat(e.f16, 16, 16, 0); MB = e.coopmat(e.f16, 16, 16, 1)
    pWG = e.ptr("Workgroup", e.uvec4); pSB4 = e.ptr("StorageBuffer", e.uvec4); pSBv = e.ptr("StorageBuffer", e.vec4)
    pPCu = e.ptr("PushConstant", e.u32); pPCf = e.ptr("PushConstant", e.f32); pIn = e.ptr("Input", e.u32)
    e.begin()
    tid = e.load(e.u32, e.ac(pIn, lid, e.cu(0))); sg = e.load(e.u32, sgid); lane = e.load(e.u32, lane_v) if epi == "staged" else None
    WNS = WN.bit_length() - 1; wm = e.shr(sg, e.cu(WNS)); wn = e.band(sg, e.cu(WN - 1))          # subgroup sg -> (wm, wn)
    row0 = e.mul(e.load(e.u32, e.ac(pIn, wgid, e.cu(1))), e.cu(BM)); col0 = e.mul(e.load(e.u32, e.ac(pIn, wgid, e.cu(0))), e.cu(BN))
    N = e.load(e.u32, e.ac(pPCu, pc, e.ci(1))); K = e.load(e.u32, e.ac(pPCu, pc, e.ci(2))); os_ = e.load(e.f32, e.ac(pPCf, pc, e.ci(4)))
    KU = e.shr(K, e.cu(EPSS))                                        # the row stride of A and of W in uvec4
    z32 = e.cmat0(ACC, e.cf(0.0)); z16 = e.cmat0(A16, e.ch0())
    acc = {(im, jn): e.var(ACC, z32) for im in range(TM) for jn in range(TN)}
    a16 = {(im, jn): e.var(A16, z16) for im in range(TM) for jn in range(TN)}
    for v in acc.values(): e.set(v, z32)
    for v in a16.values(): e.set(v, z16)
    srow = [e.add(e.add(row0, e.mul(wm, e.cu(SM))), e.cu(im * 16)) for im in range(TM)]      # this subgroup's tile rows
    scol = [e.add(e.add(col0, e.mul(wn, e.cu(SN))), e.cu(jn * 16)) for jn in range(TN)]      # and columns
    def pieces_of(base0, n):
        """the n uvec4 pieces this thread stages per slab of one matrix: cidx = tid + 256 i -> row r = cidx >> US, uvec4 column c = cidx & (U - 1)"""
        out = []
        for i in range(n):
            cidx = e.add(tid, e.cu(i * 256)); r = e.shr(cidx, e.cu(US)); c = e.band(cidx, e.cu(U - 1))
            out.append((e.shl(c, e.cu(EPSS)), e.add(e.mul(r, e.cu(ROWV)), c), e.mul(e.add(base0, r), KU)))   # (kk elements, shared index, the row's base in uvec4)
        return out
    pa_pieces = pieces_of(row0, PA); pb_pieces = pieces_of(col0, PB)
    pa = [e.var(e.uvec4) for _ in range(PA)]; pb = [e.var(e.uvec4) for _ in range(PB)]
    def gload(base, rowKU, gk):
        """the uvec4 of row base rowKU at elements gk; zero beyond K"""
        v = e.var(e.uvec4); t, f, m2 = e.if_else(e.ult(gk, K))
        e.set(v, e.load(e.uvec4, e.ac(pSB4, base, e.ci(0), e.add(rowKU, e.shr(gk, e.cu(EPSS)))))); e.branch(m2)
        e.start_block(f); e.set(v, e.cuvec4_0()); e.branch(m2)
        e.start_block(m2); return e.get(e.uvec4, v)
    for (kk, sidx, rb) in pa_pieces: e.store(e.ac(pWG, As, sidx), gload(A, rb, kk))             # slab 0 straight into shared memory
    for (kk, sidx, rb) in pb_pieces: e.store(e.ac(pWG, Bs, sidx), gload(W, rb, kk))
    e.barrier_workgroup()
    kb = e.var(e.u32); e.set(kb, e.cu(0))
    BKS = BK.bit_length() - 1                                                                      # log2 BK (BK a power of two)
    assert 1 << BKS == BK
    def ksteps(kbv, offA, offB):
        """the slab's guarded k-steps out of the shared slab at uvec4 offsets offA / offB (None for the single-buffer form), into the f16 accumulators"""
        def at(off, idx): return idx if off is None else e.add(off, idx)
        for v in a16.values(): e.set(v, z16)                                                       # the slab's f16 accumulators at zero
        kts = e.umin(e.cu(NSTEP), e.shr(e.sub(K, kbv), e.cu(KTS)))                                 # the slab's k-steps (guarded: K may end inside the slab)
        for kt_ in range(NSTEP):
            tk_, mk_ = e.if_(e.ult(e.cu(kt_), kts))
            k2 = e.cu(kt_ * KSV)
            ma = [e.cm_load(MA, e.ac(pWG, As, at(offA, e.add(e.mul(e.add(e.mul(wm, e.cu(SM)), e.cu(im * 16)), e.cu(ROWV)), k2))), False, e.cu(ROWV)) for im in range(TM)]
            for jn in range(TN):
                mb = e.cm_load(MB, e.ac(pWG, Bs, at(offB, e.add(e.mul(e.add(e.mul(wn, e.cu(SN)), e.cu(jn * 16)), e.cu(ROWV)), k2))), True, e.cu(ROWV))
                for im in range(TM): e.set(a16[(im, jn)], e.cm_muladd(A16, ma[im], mb, e.get(A16, a16[(im, jn)])))
            e.branch(mk_); e.start_block(mk_)
        for k_ in acc: e.set(acc[k_], e.fadd(ACC, e.get(ACC, acc[k_]), e.fconv(ACC, e.get(A16, a16[k_]))))   # the slab's sums into f32
    def body_prefetch():                                                                           # the register-prefetch form: two barriers a slab
        kbv = e.get(e.u32, kb); more = e.ult(e.add(kbv, e.cu(BK)), K)
        t, merge = e.if_(more)                                                                     # prefetch the next slab's pieces into registers
        for i, (kk, sidx, rb) in enumerate(pa_pieces): e.set(pa[i], gload(A, rb, e.add(e.add(kbv, e.cu(BK)), kk)))
        for i, (kk, sidx, rb) in enumerate(pb_pieces): e.set(pb[i], gload(W, rb, e.add(e.add(kbv, e.cu(BK)), kk)))
        e.branch(merge); e.start_block(merge)
        ksteps(kbv, None, None)
        e.barrier_workgroup()
        t, merge = e.if_(more)                                                                     # the prefetched slab into shared memory
        for i, (kk, sidx, rb) in enumerate(pa_pieces): e.store(e.ac(pWG, As, sidx), e.get(e.uvec4, pa[i]))
        for i, (kk, sidx, rb) in enumerate(pb_pieces): e.store(e.ac(pWG, Bs, sidx), e.get(e.uvec4, pb[i]))
        e.barrier_workgroup(); e.branch(merge); e.start_block(merge)
    def body_dbuf():                                                                               # the double-buffered form: one barrier a slab
        kbv = e.get(e.u32, kb); more = e.ult(e.add(kbv, e.cu(BK)), K)
        par = e.band(e.shr(kbv, e.cu(BKS)), e.cu(1)); npar = e.band(e.add(par, e.cu(1)), e.cu(1))   # this slab's buffer, the next one's
        offA, offB = e.mul(par, e.cu(BM * ROWV)), e.mul(par, e.cu(BN * ROWV))
        noffA, noffB = e.mul(npar, e.cu(BM * ROWV)), e.mul(npar, e.cu(BN * ROWV))
        t, merge = e.if_(more)                                                                     # the next slab straight into the other buffer
        for i, (kk, sidx, rb) in enumerate(pa_pieces): e.store(e.ac(pWG, As, e.add(noffA, sidx)), gload(A, rb, e.add(e.add(kbv, e.cu(BK)), kk)))
        for i, (kk, sidx, rb) in enumerate(pb_pieces): e.store(e.ac(pWG, Bs, e.add(noffB, sidx)), gload(W, rb, e.add(e.add(kbv, e.cu(BK)), kk)))
        e.branch(merge); e.start_block(merge)
        ksteps(kbv, offA, offB)
        e.barrier_workgroup()                                                                      # the next buffer visible; this one free to be overwritten next time
    e.loop(lambda: e.ult(e.get(e.u32, kb), K), body_dbuf if dbuf else body_prefetch, lambda: e.set(kb, e.add(e.get(e.u32, kb), e.cu(BK))))
    N4 = e.shr(N, e.cu(2))
    if epi == "store":                                                                             # the epilogue: out = acc * os + bias, f32
        for jn in range(TN):
            bm = e.cm_load(ACC, e.ac(pSBv, Bias, e.ci(0), e.shr(scol[jn], e.cu(2))), False, e.cu(0))   # the bias row as a matrix: row stride 0
            for im in range(TM):
                v = e.fadd(ACC, e.ins("OpMatrixTimesScalar", e.get(ACC, acc[(im, jn)]), os_, rt=ACC), bm)
                e.cm_store(e.ac(pSBv, O32, e.ci(0), e.shr(e.add(e.mul(srow[im], N), scol[jn]), e.cu(2))), v, False, N4)
    else:                                                                                          # the staged epilogue (the fp8 kernel's form), rounds of 16 x 32 f32 a subgroup
        assert TN % 2 == 0 and NB * BM * ROWV >= 8 * 128, "the rounds pair the column tiles; 8 regions of 128 uvec4 must fit in As"
        e.barrier_workgroup()                                                                      # every subgroup done reading the last slab before As is reused
        ebase = e.mul(sg, e.cu(128)); osv = e.construct(e.vec4, os_, os_, os_, os_)
        for im in range(TM):
            for h in range(TN // 2):
                e.cm_store(e.ac(pWG, As, ebase), e.get(ACC, acc[(im, 2 * h)]), False, e.cu(8))            # the two tiles side by side: 16 rows of 8 uvec4
                e.cm_store(e.ac(pWG, As, e.add(ebase, e.cu(4))), e.get(ACC, acc[(im, 2 * h + 1)]), False, e.cu(8))
                e.barrier_subgroup()
                for q in range(4):                                                                 # 128 uvec4 a round: lane + 32 q -> row idx >> 3, vec4 column idx & 7
                    idx = e.add(lane, e.cu(32 * q)); row = e.shr(idx, e.cu(3)); c4 = e.band(idx, e.cu(7))
                    v = e.bitcast(e.vec4, e.load(e.uvec4, e.ac(pWG, As, e.add(ebase, idx))))
                    b4 = e.load(e.vec4, e.ac(pSBv, Bias, e.ci(0), e.add(e.shr(scol[2 * h], e.cu(2)), c4)))
                    o = e.add(e.mul(e.add(srow[im], row), N4), e.add(e.shr(scol[2 * h], e.cu(2)), c4))
                    e.store(e.ac(pSBv, O32, e.ci(0), o), e.fadd(e.vec4, e.fmul(e.vec4, v, osv), b4))
                e.barrier_subgroup()                                                               # the region free before the next round
    e.finish(); return e.m

def name_of(fmt, BM, BN, BK, dbuf=False, epi="store"): return "tc_gemm_%s_w%dx%dx%d%s%s" % (fmt, BM, BN, BK, "d" if dbuf else "", "e" if epi == "staged" else "")

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "build", "bin"); os.makedirs(out, exist_ok=True)
    for (fmt, BM, BN, BK, WM, WN) in (("fp8", 256, 128, 64, 4, 2), ("f16", 256, 128, 32, 4, 2)):
        p = os.path.join(out, name_of(fmt, BM, BN, BK) + ".spv"); n = build_gemm(fmt, BM, BN, BK, WM, WN).write(p); print("%s: %d words -> %s" % (name_of(fmt, BM, BN, BK), n, p))
