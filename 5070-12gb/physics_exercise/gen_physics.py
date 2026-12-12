#!/usr/bin/env python3
r"""gen_physics.py -- the SPIR-V modules of the physics exercise, written with the folder's own emitter (spirv\gen_spirv.py, class E).

The simulation is a spectral wave tank (see physics.cpp): every time step moves the height field u and its velocity v into the cosine basis and
back, U^ = D U D^T and U = D^T U^ D, which is EIGHT dense N x N x N matrix products a step.  The same step is emitted twice:

  the STOCK path -- what the card does without the tensor-core path.  Capabilities: Shader, VulkanMemoryModel.  Nothing else.
      ph_sgemm_f32.spv        out = A * W^T * os in FP32 on the ordinary shader cores: a 64 x 128 tile a workgroup, 32 of K a slab staged in shared
                              memory (the next slab prefetched into registers), every thread a 4 x 8 register tile = 32 FMA per k.  This is the
                              textbook tiled SGEMM; it is meant to be a good one, so the comparison is not against a straw man.
      ph_modal_f32.spv        the exact propagator of every mode: u^' = a u^ + b v^, v^' = c u^ + a v^   (FP32 out)
      ph_phys_f32.spv         the tank itself, in physical space: the wave maker, a raindrop, rocks / walls / the absorbing rim   (FP32 out)

  the UNLOCKED path -- the same step on the tensor cores.
      ph_gemm_f16_h.spv       gen_tc_wide.build_gemm("f16", 128, 64, 64, 4, 2, epi="staged") (the folder's fastest fp16 kernel: 16 x 16 x 16
                              OpCooperativeMatrixMulAddKHR, f16 slab accumulators folded into f32) with ONE change: the epilogue stores f16, so the
                              product can be the next product's operand without a conversion pass.  No bias.
      ..\bin\tc_gemm_f16_w128x64x64e.spv   the shipped kernel itself, unchanged, for the second product of each transform (f32 out)
      ph_modal_f16.spv / ph_phys_f16.spv   the same two element-wise stages, storing f16 for the next product

Interfaces (the runner's 6 storage bindings + 32 bytes of push constants):
  the GEMMs: tc_gemm's own (0 A, 1 W, 4 out; push constants M N K mode os ...).  Dispatch (N / 64, M / 128) for the tensor kernel, (N / 128, M / 64) stock.
  modal: 0 U^ (f32), 1 V^ (f32), 2 coefficients (3 vec4 a quad: a, b, c), 3 U^ out, 4 V^ out.  Push constant 0 = N.  One vec4 (4 cells) a thread.
  phys:  0 U (f32), 1 V (f32), 2 mask (f32), 3 U out, 4 V out, 5 display (f32, N/4 x N/4, written when flags & 1).
         Push constants: u32 N, u32 flags, f32 src, f32 drop_x, f32 drop_y, f32 drop_amp, f32 drop_inv_r2, u32 src_quad.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.pycache_prefix = os.path.join(ROOT, "build", "pycache"); sys.path.insert(0, os.path.join(ROOT, "spirv"))
from spv import Module, G, disassemble
from gen_spirv import E

class EStock(E):
    """E without the f16 / fp8 types: a module built on it declares nothing a stock FP32 shader would not"""
    def __init__(self, local_size, caps, exts):
        m = self.m = Module((1, 6))
        for c in caps: m.cap(c)
        for x in exts: m.ext(x)
        self.glsl = m.ins(m.imports, "OpExtInstImport", "GLSL.std.450", result=True)
        m.ins(m.memmodel, "OpMemoryModel", G.enum("AddressingModel", "Logical"), G.enum("MemoryModel", "Vulkan"))
        self.local_size = local_size; self.interface = []
        self.void = m.type("OpTypeVoid"); self.bool = m.type("OpTypeBool")
        self.u32 = m.type("OpTypeInt", 32, 0); self.i32 = m.type("OpTypeInt", 32, 1); self.f32 = m.type("OpTypeFloat", 32)
        self.uvec3 = m.type("OpTypeVector", self.u32, 3); self.uvec4 = m.type("OpTypeVector", self.u32, 4); self.vec4 = m.type("OpTypeVector", self.f32, 4)
        self.fn_type = m.type("OpTypeFunction", self.void)
        self.blocks = []; self.cur = None; self.locals = []; self.fn_id = m.id(); self.entry_label = m.id()
        self.loops = []; self.functions = []; self._fn_saved = None; self.np_access = False; self.sc_of_ptr = {}; self.sc_of_id = {}; self.view_shift = {}

def buffer8(e, binding, elem_t, name):
    """a storage buffer of 8-byte elements (a vector of 4 halves); E.buffer knows the strides 1, 2, 4 and 16 only"""
    m = e.m; arr = m.ins(m.types, "OpTypeRuntimeArray", elem_t, result=True); m.decorate(arr, "ArrayStride", 8)
    st = m.ins(m.types, "OpTypeStruct", arr, result=True); m.decorate(st, "Block"); m.member_decorate(st, 0, "Offset", 0)
    v = m.ins(m.types, "OpVariable", G.enum("StorageClass", "StorageBuffer"), result=True, result_type=e.ptr("StorageBuffer", st))
    m.decorate(v, "DescriptorSet", 0); m.decorate(v, "Binding", binding); m.name(v, name); e.interface.append(v); return v

# ======================================================================= the stock path: FP32 SGEMM on the shader cores
def build_sgemm(RM=4, RN=8, BK=32):
    """out[m][n] = os * sum_k A[m][k] W[n][k], all f32.  256 threads = a 16 x 16 grid, each owning RM x RN outputs: the tile is 16 RM x 16 RN.
    The shared slabs are laid out so that the 16 threads of a grid row (column) read 16 CONSECUTIVE vec4 for a given (register row, k): with the
    plain row-major slab every lane of a warp read a different row and the kernel ran at 5 - 6 TFLOP/s; this layout runs at 12 - 13 on the RTX 5070,
    where a loop of nothing but FP32 FMAs (no memory at all) measures 20.  Swept: (RM, RN, BK) = (4,8,32) 12.7, (8,8,32) 12.2, (8,4,32) 12.0, (4,4,32) 10.5."""
    assert RN % 4 == 0 and BK % 4 == 0
    BM, BN, KQ = 16 * RM, 16 * RN, BK // 4; assert KQ & (KQ - 1) == 0; KQS = KQ.bit_length() - 1
    assert (BM * KQ) % 256 == 0 and (BN * KQ) % 256 == 0
    PA, PB = BM * KQ // 256, BN * KQ // 256                         # vec4 pieces a thread stages per slab
    e = EStock((256, 1, 1), ["Shader", "VulkanMemoryModel"], [])
    lid = e.builtin("LocalInvocationId", e.uvec3); wgid = e.builtin("WorkgroupId", e.uvec3)
    pc = e.push_block([e.u32, e.u32, e.u32, e.u32, e.f32, e.f32, e.u32, e.u32])
    A = e.buffer(0, e.vec4, 16, "A"); W = e.buffer(1, e.vec4, 16, "W"); O = e.buffer(4, e.vec4, 16, "O32")
    As = e.shared(e.vec4, BM * KQ, "As"); Bs = e.shared(e.vec4, BN * KQ, "Bs")   # [register row][vec4 of k][thread-grid row]
    pWG = e.ptr("Workgroup", e.vec4); pSB = e.ptr("StorageBuffer", e.vec4); pPCu = e.ptr("PushConstant", e.u32); pPCf = e.ptr("PushConstant", e.f32); pIn = e.ptr("Input", e.u32)
    e.begin()
    tid = e.load(e.u32, e.ac(pIn, lid, e.cu(0))); ty = e.shr(tid, e.cu(4)); tx = e.band(tid, e.cu(15))
    row0 = e.mul(e.load(e.u32, e.ac(pIn, wgid, e.cu(1))), e.cu(BM)); col0 = e.mul(e.load(e.u32, e.ac(pIn, wgid, e.cu(0))), e.cu(BN))
    N = e.load(e.u32, e.ac(pPCu, pc, e.ci(1))); K = e.load(e.u32, e.ac(pPCu, pc, e.ci(2))); os_ = e.load(e.f32, e.ac(pPCf, pc, e.ci(4)))
    K4 = e.shr(K, e.cu(2)); zero = e.cvec4(0.0)
    acc = [[e.var(e.vec4, zero) for _ in range(RN // 4)] for _ in range(RM)]
    for r in acc:
        for v in r: e.set(v, zero)
    def pieces(base0, n, R):
        out = []
        for i in range(n):
            cidx = e.add(tid, e.cu(256 * i)); r = e.shr(cidx, e.cu(KQS)); c = e.band(cidx, e.cu(KQ - 1))                     # tile row r, vec4 column c
            sh = e.add(e.mul(e.add(e.mul(e.band(r, e.cu(R - 1)), e.cu(KQ)), c), e.cu(16)), e.shr(r, e.cu(R.bit_length() - 1)))   # [r % R][c][r / R]
            out.append((sh, e.add(e.mul(e.add(base0, r), K4), c)))              # (the shared index, the global vec4 index at k = 0)
        return out
    assert RM & (RM - 1) == 0 and RN & (RN - 1) == 0
    pa_p = pieces(row0, PA, RM); pb_p = pieces(col0, PB, RN)
    pa = [e.var(e.vec4) for _ in range(PA)]; pb = [e.var(e.vec4) for _ in range(PB)]
    for (s, g) in pa_p: e.store(e.ac(pWG, As, s), e.load(e.vec4, e.ac(pSB, A, e.ci(0), g)))        # slab 0 straight into shared memory
    for (s, g) in pb_p: e.store(e.ac(pWG, Bs, s), e.load(e.vec4, e.ac(pSB, W, e.ci(0), g)))
    e.barrier_workgroup()
    kb = e.var(e.u32); e.set(kb, e.cu(0))
    def body():
        kbv = e.get(e.u32, kb); nk4 = e.shr(e.add(kbv, e.cu(BK)), e.cu(2)); more = e.ult(e.add(kbv, e.cu(BK)), K)
        t, merge = e.if_(more)                                                                     # the next slab on its way while this one is multiplied
        for i, (s, g) in enumerate(pa_p): e.set(pa[i], e.load(e.vec4, e.ac(pSB, A, e.ci(0), e.add(g, nk4))))
        for i, (s, g) in enumerate(pb_p): e.set(pb[i], e.load(e.vec4, e.ac(pSB, W, e.ci(0), e.add(g, nk4))))
        e.branch(merge); e.start_block(merge)
        for c in range(KQ):                                                                        # 4 of K: RM + RN shared loads, 4 RM RN FMA
            a = [e.load(e.vec4, e.ac(pWG, As, e.add(ty, e.cu((i * KQ + c) * 16)))) for i in range(RM)]
            b = [e.load(e.vec4, e.ac(pWG, Bs, e.add(tx, e.cu((j * KQ + c) * 16)))) for j in range(RN)]
            for k in range(4):
                bt = [e.construct(e.vec4, *[e.extract(e.f32, b[4 * jq + jj], k) for jj in range(4)]) for jq in range(RN // 4)]
                for i in range(RM):
                    s = e.extract(e.f32, a[i], k); av = e.construct(e.vec4, s, s, s, s)
                    for jq in range(RN // 4): e.set(acc[i][jq], e.fma(e.vec4, av, bt[jq], e.get(e.vec4, acc[i][jq])))
        e.barrier_workgroup()
        t, merge = e.if_(more)
        for i, (s, g) in enumerate(pa_p): e.store(e.ac(pWG, As, s), e.get(e.vec4, pa[i]))
        for i, (s, g) in enumerate(pb_p): e.store(e.ac(pWG, Bs, s), e.get(e.vec4, pb[i]))
        e.barrier_workgroup(); e.branch(merge); e.start_block(merge)
    e.loop(lambda: e.ult(e.get(e.u32, kb), K), body, lambda: e.set(kb, e.add(e.get(e.u32, kb), e.cu(BK))))
    for i in range(RM):
        rowN = e.mul(e.add(e.add(row0, e.mul(ty, e.cu(RM))), e.cu(i)), N)
        for jq in range(RN // 4):
            o = e.shr(e.add(rowN, e.add(e.add(col0, e.mul(tx, e.cu(RN))), e.cu(4 * jq))), e.cu(2))
            e.store(e.ac(pSB, O, e.ci(0), o), e.vts(e.get(e.vec4, acc[i][jq]), os_))
    e.finish(); return e.m

# ======================================================================= the unlocked path: the folder's fastest fp16 kernel, storing f16
def build_gemm_f16_h(BM=128, BN=64, BK=64, WM=4, WN=2):
    """gen_tc_wide.build_gemm("f16", 128, 64, 64, 4, 2, epi="staged") line for line (the register-prefetch slab loop, f16 slab accumulators folded
    into f32, the staged epilogue), except that the epilogue converts each vec4 to 4 halves and stores those (binding 4, 8-byte elements), and there
    is no bias.  out = acc * os."""
    KT = 16; TM, TN = BM // (16 * WM), BN // (16 * WN); SM, SN = BM // WM, BN // WN
    U = BK * 2 // 16; US = U.bit_length() - 1; ROWV = U + 1; NSTEP = BK // KT; KSV = KT * 2 // 16; KTS = 4; EPSS = 3
    PA, PB = BM * U // 256, BN * U // 256
    assert (BM + BN) * ROWV * 16 <= 49152 and TN % 2 == 0 and BM * ROWV >= 8 * 128
    e = E((256, 1, 1), ["Shader", "Float16", "GroupNonUniform", "VulkanMemoryModel", "CooperativeMatrixKHR", "StorageBuffer16BitAccess"], ["SPV_KHR_cooperative_matrix"])
    hvec4 = e.m.type("OpTypeVector", e.f16, 4)
    lid = e.builtin("LocalInvocationId", e.uvec3); sgid = e.builtin("SubgroupId", e.u32); wgid = e.builtin("WorkgroupId", e.uvec3); lane_v = e.builtin("SubgroupLocalInvocationId", e.u32)
    pc = e.push_block([e.u32, e.u32, e.u32, e.u32, e.f32, e.f32, e.u32, e.u32])
    A = e.buffer(0, e.uvec4, 16, "A"); W = e.buffer(1, e.uvec4, 16, "W"); O16 = buffer8(e, 4, hvec4, "O16")
    As = e.shared(e.uvec4, BM * ROWV, "As"); Bs = e.shared(e.uvec4, BN * ROWV, "Bs")
    ACC = e.coopmat(e.f32, 16, 16, 2); A16 = e.coopmat(e.f16, 16, 16, 2); MA = e.coopmat(e.f16, 16, 16, 0); MB = e.coopmat(e.f16, 16, 16, 1)
    pWG = e.ptr("Workgroup", e.uvec4); pSB4 = e.ptr("StorageBuffer", e.uvec4); pSBh = e.ptr("StorageBuffer", hvec4)
    pPCu = e.ptr("PushConstant", e.u32); pPCf = e.ptr("PushConstant", e.f32); pIn = e.ptr("Input", e.u32)
    e.begin()
    tid = e.load(e.u32, e.ac(pIn, lid, e.cu(0))); sg = e.load(e.u32, sgid); lane = e.load(e.u32, lane_v)
    WNS = WN.bit_length() - 1; wm = e.shr(sg, e.cu(WNS)); wn = e.band(sg, e.cu(WN - 1))
    row0 = e.mul(e.load(e.u32, e.ac(pIn, wgid, e.cu(1))), e.cu(BM)); col0 = e.mul(e.load(e.u32, e.ac(pIn, wgid, e.cu(0))), e.cu(BN))
    N = e.load(e.u32, e.ac(pPCu, pc, e.ci(1))); K = e.load(e.u32, e.ac(pPCu, pc, e.ci(2))); os_ = e.load(e.f32, e.ac(pPCf, pc, e.ci(4)))
    KU = e.shr(K, e.cu(EPSS)); z32 = e.cmat0(ACC, e.cf(0.0)); z16 = e.cmat0(A16, e.ch0())
    acc = {(im, jn): e.var(ACC, z32) for im in range(TM) for jn in range(TN)}; a16 = {(im, jn): e.var(A16, z16) for im in range(TM) for jn in range(TN)}
    for v in acc.values(): e.set(v, z32)
    for v in a16.values(): e.set(v, z16)
    srow = [e.add(e.add(row0, e.mul(wm, e.cu(SM))), e.cu(im * 16)) for im in range(TM)]
    scol = [e.add(e.add(col0, e.mul(wn, e.cu(SN))), e.cu(jn * 16)) for jn in range(TN)]
    def pieces_of(base0, n):
        out = []
        for i in range(n):
            cidx = e.add(tid, e.cu(i * 256)); r = e.shr(cidx, e.cu(US)); c = e.band(cidx, e.cu(U - 1))
            out.append((e.shl(c, e.cu(EPSS)), e.add(e.mul(r, e.cu(ROWV)), c), e.mul(e.add(base0, r), KU)))
        return out
    pa_pieces = pieces_of(row0, PA); pb_pieces = pieces_of(col0, PB)
    pa = [e.var(e.uvec4) for _ in range(PA)]; pb = [e.var(e.uvec4) for _ in range(PB)]
    def gload(base, rowKU, gk):
        v = e.var(e.uvec4); t, f, m2 = e.if_else(e.ult(gk, K))
        e.set(v, e.load(e.uvec4, e.ac(pSB4, base, e.ci(0), e.add(rowKU, e.shr(gk, e.cu(EPSS)))))); e.branch(m2)
        e.start_block(f); e.set(v, e.cuvec4_0()); e.branch(m2)
        e.start_block(m2); return e.get(e.uvec4, v)
    for (kk, sidx, rb) in pa_pieces: e.store(e.ac(pWG, As, sidx), gload(A, rb, kk))
    for (kk, sidx, rb) in pb_pieces: e.store(e.ac(pWG, Bs, sidx), gload(W, rb, kk))
    e.barrier_workgroup()
    kb = e.var(e.u32); e.set(kb, e.cu(0))
    def body():
        kbv = e.get(e.u32, kb); more = e.ult(e.add(kbv, e.cu(BK)), K)
        t, merge = e.if_(more)
        for i, (kk, sidx, rb) in enumerate(pa_pieces): e.set(pa[i], gload(A, rb, e.add(e.add(kbv, e.cu(BK)), kk)))
        for i, (kk, sidx, rb) in enumerate(pb_pieces): e.set(pb[i], gload(W, rb, e.add(e.add(kbv, e.cu(BK)), kk)))
        e.branch(merge); e.start_block(merge)
        for v in a16.values(): e.set(v, z16)
        kts = e.umin(e.cu(NSTEP), e.shr(e.sub(K, kbv), e.cu(KTS)))
        for kt_ in range(NSTEP):
            tk_, mk_ = e.if_(e.ult(e.cu(kt_), kts)); k2 = e.cu(kt_ * KSV)
            ma = [e.cm_load(MA, e.ac(pWG, As, e.add(e.mul(e.add(e.mul(wm, e.cu(SM)), e.cu(im * 16)), e.cu(ROWV)), k2)), False, e.cu(ROWV)) for im in range(TM)]
            for jn in range(TN):
                mb = e.cm_load(MB, e.ac(pWG, Bs, e.add(e.mul(e.add(e.mul(wn, e.cu(SN)), e.cu(jn * 16)), e.cu(ROWV)), k2)), True, e.cu(ROWV))
                for im in range(TM): e.set(a16[(im, jn)], e.cm_muladd(A16, ma[im], mb, e.get(A16, a16[(im, jn)])))      # THE TENSOR-CORE INSTRUCTION
            e.branch(mk_); e.start_block(mk_)
        for k_ in acc: e.set(acc[k_], e.fadd(ACC, e.get(ACC, acc[k_]), e.fconv(ACC, e.get(A16, a16[k_]))))
        e.barrier_workgroup()
        t, merge = e.if_(more)
        for i, (kk, sidx, rb) in enumerate(pa_pieces): e.store(e.ac(pWG, As, sidx), e.get(e.uvec4, pa[i]))
        for i, (kk, sidx, rb) in enumerate(pb_pieces): e.store(e.ac(pWG, Bs, sidx), e.get(e.uvec4, pb[i]))
        e.barrier_workgroup(); e.branch(merge); e.start_block(merge)
    e.loop(lambda: e.ult(e.get(e.u32, kb), K), body, lambda: e.set(kb, e.add(e.get(e.u32, kb), e.cu(BK))))
    N4 = e.shr(N, e.cu(2))
    e.barrier_workgroup()
    ebase = e.mul(sg, e.cu(128)); osv = e.construct(e.vec4, os_, os_, os_, os_)
    for im in range(TM):
        for h in range(TN // 2):
            e.cm_store(e.ac(pWG, As, ebase), e.get(ACC, acc[(im, 2 * h)]), False, e.cu(8))
            e.cm_store(e.ac(pWG, As, e.add(ebase, e.cu(4))), e.get(ACC, acc[(im, 2 * h + 1)]), False, e.cu(8))
            e.barrier_subgroup()
            for q in range(4):
                idx = e.add(lane, e.cu(32 * q)); row = e.shr(idx, e.cu(3)); c4 = e.band(idx, e.cu(7))
                v = e.bitcast(e.vec4, e.load(e.uvec4, e.ac(pWG, As, e.add(ebase, idx))))
                o = e.add(e.mul(e.add(srow[im], row), N4), e.add(e.shr(scol[2 * h], e.cu(2)), c4))
                e.store(e.ac(pSBh, O16, e.ci(0), o), e.fconv(hvec4, e.fmul(e.vec4, v, osv)))                         # THE ONE CHANGE: f16 out
            e.barrier_subgroup()
    e.finish(); return e.m

# ======================================================================= the two element-wise stages (both paths; only the stored type differs)
def _elementwise(half):
    """the common head: a builder, the output type, q = this thread's vec4 (4 cells), N, N / 4; threads beyond the field return"""
    if half: e = E((256, 1, 1), ["Shader", "Float16", "VulkanMemoryModel", "StorageBuffer16BitAccess"], []); ot = e.m.type("OpTypeVector", e.f16, 4)
    else: e = EStock((256, 1, 1), ["Shader", "VulkanMemoryModel"], []); ot = e.vec4
    gid = e.builtin("GlobalInvocationId", e.uvec3)
    return e, ot, gid
def _out(e, half, binding, ot, name): return buffer8(e, binding, ot, name) if half else e.buffer(binding, ot, 16, name)

def build_modal(half):
    e, ot, gid = _elementwise(half)
    pc = e.push_block([e.u32] * 8)
    Uh = e.buffer(0, e.vec4, 16, "Uh"); Vh = e.buffer(1, e.vec4, 16, "Vh"); Co = e.buffer(2, e.vec4, 16, "Coef"); Uo = _out(e, half, 3, ot, "Uo"); Vo = _out(e, half, 4, ot, "Vo")
    pSB = e.ptr("StorageBuffer", e.vec4); pSBo = e.ptr("StorageBuffer", ot); pPCu = e.ptr("PushConstant", e.u32); pIn = e.ptr("Input", e.u32)
    e.begin()
    q = e.load(e.u32, e.ac(pIn, gid, e.cu(0))); N = e.load(e.u32, e.ac(pPCu, pc, e.ci(0)))
    t, merge = e.if_(e.uge(q, e.mul(N, e.shr(N, e.cu(2))))); e.ins("OpReturn"); e.start_block(merge)
    u = e.load(e.vec4, e.ac(pSB, Uh, e.ci(0), q)); v = e.load(e.vec4, e.ac(pSB, Vh, e.ci(0), q)); q3 = e.mul(q, e.cu(3))
    a = e.load(e.vec4, e.ac(pSB, Co, e.ci(0), q3)); b = e.load(e.vec4, e.ac(pSB, Co, e.ci(0), e.add(q3, e.cu(1)))); c = e.load(e.vec4, e.ac(pSB, Co, e.ci(0), e.add(q3, e.cu(2))))
    un = e.fma(e.vec4, a, u, e.fmul(e.vec4, b, v)); vn = e.fma(e.vec4, c, u, e.fmul(e.vec4, a, v))
    e.store(e.ac(pSBo, Uo, e.ci(0), q), e.fconv(ot, un) if half else un); e.store(e.ac(pSBo, Vo, e.ci(0), q), e.fconv(ot, vn) if half else vn)
    e.finish(); return e.m

def build_phys(half):
    e, ot, gid = _elementwise(half)
    pc = e.push_block([e.u32, e.u32, e.f32, e.f32, e.f32, e.f32, e.f32, e.u32])     # N flags src drop_x drop_y drop_amp drop_inv_r2 src_quad
    Ui = e.buffer(0, e.vec4, 16, "U"); Vi = e.buffer(1, e.vec4, 16, "V"); Mk = e.buffer(2, e.vec4, 16, "Mask"); Uo = _out(e, half, 3, ot, "Uo"); Vo = _out(e, half, 4, ot, "Vo")
    Dp = e.buffer(5, e.f32, 4, "Disp")
    pSB = e.ptr("StorageBuffer", e.vec4); pSBo = e.ptr("StorageBuffer", ot); pSBf = e.ptr("StorageBuffer", e.f32)
    pPCu = e.ptr("PushConstant", e.u32); pPCf = e.ptr("PushConstant", e.f32); pIn = e.ptr("Input", e.u32)
    c0123 = e.m.ins(e.m.types, "OpConstantComposite", e.cf(0.0), e.cf(1.0), e.cf(2.0), e.cf(3.0), result=True, result_type=e.vec4)
    def splat(s): return e.construct(e.vec4, s, s, s, s)
    e.begin()
    q = e.load(e.u32, e.ac(pIn, gid, e.cu(0))); N = e.load(e.u32, e.ac(pPCu, pc, e.ci(0))); N4 = e.shr(N, e.cu(2))
    t, merge = e.if_(e.uge(q, e.mul(N, N4))); e.ins("OpReturn"); e.start_block(merge)
    flags = e.load(e.u32, e.ac(pPCu, pc, e.ci(1))); src = e.load(e.f32, e.ac(pPCf, pc, e.ci(2))); srcq = e.load(e.u32, e.ac(pPCu, pc, e.ci(7)))
    dx0 = e.load(e.f32, e.ac(pPCf, pc, e.ci(3))); dy0 = e.load(e.f32, e.ac(pPCf, pc, e.ci(4))); damp = e.load(e.f32, e.ac(pPCf, pc, e.ci(5))); dinv = e.load(e.f32, e.ac(pPCf, pc, e.ci(6)))
    y = e.udiv(q, N4); c4 = e.umod(q, N4)
    uv = e.var(e.vec4); e.set(uv, e.load(e.vec4, e.ac(pSB, Ui, e.ci(0), q)))
    v = e.load(e.vec4, e.ac(pSB, Vi, e.ci(0), q)); m = e.load(e.vec4, e.ac(pSB, Mk, e.ci(0), q))
    v = e.fadd(e.vec4, v, splat(e.select(e.f32, e.ueq(c4, srcq), src, e.cf(0.0))))                     # the wave maker: a paddle along one column of quads
    t, merge = e.if_(e.ins("OpFOrdNotEqual", damp, e.cf(0.0), rt=e.bool))                              # a raindrop: a Gaussian bump on the surface
    dx = e.ins("OpFSub", e.fadd(e.vec4, splat(e.utof(e.shl(c4, e.cu(2)))), c0123), splat(dx0), rt=e.vec4); dy = e.ins("OpFSub", e.utof(y), dy0, rt=e.f32)
    r2 = e.fadd(e.vec4, e.fmul(e.vec4, dx, dx), splat(e.fmul(e.f32, dy, dy)))
    g = e.ins("OpExtInst", e.glsl, 27, e.vts(r2, e.ins("OpFNegate", dinv, rt=e.f32)), rt=e.vec4)                     # Exp
    e.set(uv, e.fadd(e.vec4, e.get(e.vec4, uv), e.vts(g, damp))); e.branch(merge); e.start_block(merge)
    u = e.fmul(e.vec4, e.get(e.vec4, uv), m); v = e.fmul(e.vec4, v, m)                                 # rocks, the wall, the absorbing rim
    e.store(e.ac(pSBo, Uo, e.ci(0), q), e.fconv(ot, u) if half else u); e.store(e.ac(pSBo, Vo, e.ci(0), q), e.fconv(ot, v) if half else v)
    t, merge = e.if_(e.ins("OpINotEqual", e.band(flags, e.cu(1)), e.cu(0), rt=e.bool))                 # the picture: one sample a quad on every 4th row
    t2, merge2 = e.if_(e.ueq(e.band(y, e.cu(3)), e.cu(0)))
    e.store(e.ac(pSBf, Dp, e.ci(0), e.add(e.mul(e.shr(y, e.cu(2)), N4), c4)), e.extract(e.f32, u, 0))
    e.branch(merge2); e.start_block(merge2); e.branch(merge); e.start_block(merge)
    e.finish(); return e.m

MODULES = (("ph_sgemm_f32", build_sgemm), ("ph_gemm_f16_h", build_gemm_f16_h), ("ph_modal_f32", lambda: build_modal(False)), ("ph_modal_f16", lambda: build_modal(True)),
           ("ph_phys_f32", lambda: build_phys(False)), ("ph_phys_f16", lambda: build_phys(True)))

if __name__ == "__main__":
    out = os.path.join(ROOT, "build", "5070-12gb", "physics_exercise", "bin"); dis = os.path.join(ROOT, "build", "5070-12gb", "physics_exercise", "dis"); os.makedirs(out, exist_ok=True); os.makedirs(dis, exist_ok=True)
    for name, fn in MODULES:
        p = os.path.join(out, name + ".spv"); n = fn().write(p); text = disassemble(open(p, "rb").read(), os.path.join(dis, name + ".txt"))
        caps = [l.split()[-1] for l in text.splitlines() if "OpCapability" in l]
        print("%-14s %6d words; capabilities: %s; %d x OpCooperativeMatrixMulAddKHR" % (name, n, " ".join(caps), text.count("OpCooperativeMatrixMulAddKHR")))
