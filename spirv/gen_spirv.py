#!/usr/bin/env python3
r"""gen_spirv.py -- a small SPIR-V builder (class E, on top of spv.py) and the two fp8 modules built with it:

    build_pack()   f32 features -> fp8 e4m3 (v = x * inv, clamped to +-448); 256 elements a workgroup
    build_gemm()   the fp8 cooperative-matrix GEMM: a 128 x 128 output tile per workgroup (8 subgroups), shared-memory slabs of 128 of K,
                   OpCooperativeMatrixMulAddKHR on 16 x 16 x 32 e4m3 tiles with an f16 accumulator per 128-K block summed into f32,
                   the next slab prefetched into registers, a staged epilogue

No GLSL and no glslang: every opcode, enumerant and layout rule comes from the published SPIR-V grammar (see spv.py).  The other kernels
(gen_tc16.py, gen_tc_wide.py, and the demo and physics generators) are written on the same builder.  make_modules.py writes the modules.
"""
import os, sys, struct
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from spv import Module, G, disassemble

class E:
    """the builder: types, constants, globals, one entry function with structured control flow"""
    def __init__(self, local_size, caps, exts):
        m = self.m = Module((1, 6))
        for c in caps: m.cap(c)
        for x in exts: m.ext(x)
        self.glsl = m.ins(m.imports, "OpExtInstImport", "GLSL.std.450", result=True)
        m.ins(m.memmodel, "OpMemoryModel", G.enum("AddressingModel", "Logical"), G.enum("MemoryModel", "Vulkan"))
        self.local_size = local_size
        self.interface = []
        # types
        self.void = m.type("OpTypeVoid"); self.bool = m.type("OpTypeBool")
        self.u32 = m.type("OpTypeInt", 32, 0); self.i32 = m.type("OpTypeInt", 32, 1)
        self.f32 = m.type("OpTypeFloat", 32); self.f16 = m.type("OpTypeFloat", 16)
        self.f8 = m.type("OpTypeFloat", 8, G.enum("FPEncoding", "Float8E4M3EXT"))
        self.uvec3 = m.type("OpTypeVector", self.u32, 3); self.uvec4 = m.type("OpTypeVector", self.u32, 4)
        self.vec4 = m.type("OpTypeVector", self.f32, 4); self.f8vec4 = m.type("OpTypeVector", self.f8, 4)
        self.fn_type = m.type("OpTypeFunction", self.void)
        self.blocks = []; self.cur = None; self.locals = []; self.fn_id = m.id(); self.entry_label = m.id()
        self.loops = []                  # the (merge, continue) labels of the loops being emitted, innermost last (a body may branch to its loop's continue target)
    # ---- constants
    def cu(self, v): return self.m.const(self.u32, v & 0xFFFFFFFF)
    def ci(self, v): return self.m.const(self.i32, v & 0xFFFFFFFF)
    def cf(self, v): return self.m.const(self.f32, struct.unpack("<I", struct.pack("<f", v))[0])
    def ch0(self): return self.m.const(self.f16, 0)
    def cvec4(self, x):
        c = self.cf(x); key = ("vec4c", x)
        if key not in self.m.type_cache: self.m.type_cache[key] = self.m.ins(self.m.types, "OpConstantComposite", c, c, c, c, result=True, result_type=self.vec4)
        return self.m.type_cache[key]
    def cuvec4_0(self):
        key = ("uvec4_0",)
        if key not in self.m.type_cache: z = self.cu(0); self.m.type_cache[key] = self.m.ins(self.m.types, "OpConstantComposite", z, z, z, z, result=True, result_type=self.uvec4)
        return self.m.type_cache[key]
    def cmat0(self, mat_t, scalar_zero):
        key = ("mat0", mat_t)
        if key not in self.m.type_cache: self.m.type_cache[key] = self.m.ins(self.m.types, "OpConstantComposite", scalar_zero, result=True, result_type=mat_t)
        return self.m.type_cache[key]
    # ---- types
    def ptr(self, sc, t): return self.m.type("OpTypePointer", G.enum("StorageClass", sc), t)
    def coopmat(self, comp, rows, cols, use): return self.m.type("OpTypeCooperativeMatrixKHR", comp, self.cu(3), self.cu(rows), self.cu(cols), self.cu(use))
    # ---- globals
    def builtin(self, name, t):
        v = self.m.ins(self.m.types, "OpVariable", G.enum("StorageClass", "Input"), result=True, result_type=self.ptr("Input", t))
        self.m.decorate(v, "BuiltIn", G.enum("BuiltIn", name)); self.interface.append(v); return v
    def push_block(self, members):
        st = self.m.ins(self.m.types, "OpTypeStruct", *members, result=True); self.m.decorate(st, "Block")
        for i in range(len(members)): self.m.member_decorate(st, i, "Offset", 4 * i)
        v = self.m.ins(self.m.types, "OpVariable", G.enum("StorageClass", "PushConstant"), result=True, result_type=self.ptr("PushConstant", st))
        self.interface.append(v); return v
    def buffer(self, binding, elem_t, stride, name):
        arr = self.m.ins(self.m.types, "OpTypeRuntimeArray", elem_t, result=True); self.m.decorate(arr, "ArrayStride", stride)
        st = self.m.ins(self.m.types, "OpTypeStruct", arr, result=True); self.m.decorate(st, "Block"); self.m.member_decorate(st, 0, "Offset", 0)
        v = self.m.ins(self.m.types, "OpVariable", G.enum("StorageClass", "StorageBuffer"), result=True, result_type=self.ptr("StorageBuffer", st))
        self.m.decorate(v, "DescriptorSet", 0); self.m.decorate(v, "Binding", binding); self.m.name(v, name); self.interface.append(v); return v
    def shared(self, elem_t, n, name):
        arr = self.m.type("OpTypeArray", elem_t, self.cu(n))
        v = self.m.ins(self.m.types, "OpVariable", G.enum("StorageClass", "Workgroup"), result=True, result_type=self.ptr("Workgroup", arr))
        self.m.name(v, name); self.interface.append(v); return v
    # ---- function body
    def begin(self):
        self.cur = [self.entry_label, []]; self.blocks.append(self.cur)
    def ins(self, opname, *ops, rt=None):
        return self.m.ins(self.cur[1], opname, *ops, result=rt is not None, result_type=rt)
    def var(self, t, init=None):
        """a Function-storage variable (declared in the entry block, like every compiler does)"""
        v = self.m.id(); self.locals.append((self.ptr("Function", t), v, init)); return v
    def new_label_id(self): return self.m.id()
    def start_block(self, lid):
        b = [lid, []]; self.blocks.append(b); self.cur = b
    def branch(self, lid): self.ins("OpBranch", lid)
    def branch_cond(self, c, t, f): self.ins("OpBranchConditional", c, t, f)
    def load(self, t, p): return self.ins("OpLoad", p, rt=t)
    def store(self, p, v): self.ins("OpStore", p, v)
    def ac(self, ptr_t, base, *idx): return self.ins("OpAccessChain", base, *idx, rt=ptr_t)
    def get(self, t, v): return self.load(t, v)
    def set(self, v, x): self.store(v, x)
    # arithmetic (u32 unless stated)
    def add(self, a, b): return self.ins("OpIAdd", a, b, rt=self.u32)
    def sub(self, a, b): return self.ins("OpISub", a, b, rt=self.u32)
    def mul(self, a, b): return self.ins("OpIMul", a, b, rt=self.u32)
    def udiv(self, a, b): return self.ins("OpUDiv", a, b, rt=self.u32)
    def umod(self, a, b): return self.ins("OpUMod", a, b, rt=self.u32)
    def shl(self, a, b): return self.ins("OpShiftLeftLogical", a, b, rt=self.u32)
    def shr(self, a, b): return self.ins("OpShiftRightLogical", a, b, rt=self.u32)
    def band(self, a, b): return self.ins("OpBitwiseAnd", a, b, rt=self.u32)
    def ult(self, a, b): return self.ins("OpULessThan", a, b, rt=self.bool)
    def uge(self, a, b): return self.ins("OpUGreaterThanEqual", a, b, rt=self.bool)
    def ueq(self, a, b): return self.ins("OpIEqual", a, b, rt=self.bool)
    def select(self, t, c, a, b): return self.ins("OpSelect", c, a, b, rt=t)
    def umin(self, a, b): return self.ins("OpExtInst", self.glsl, 38, a, b, rt=self.u32)          # UMin
    def fmul(self, t, a, b): return self.ins("OpFMul", a, b, rt=t)
    def fadd(self, t, a, b): return self.ins("OpFAdd", a, b, rt=t)
    def fma(self, t, a, b, c): return self.ins("OpExtInst", self.glsl, 50, a, b, c, rt=t)            # Fma
    def fmax(self, t, a, b): return self.ins("OpExtInst", self.glsl, 40, a, b, rt=t)                # FMax
    def fclamp(self, t, a, lo, hi): return self.ins("OpExtInst", self.glsl, 43, a, lo, hi, rt=t)     # FClamp
    def vts(self, v, s): return self.ins("OpVectorTimesScalar", v, s, rt=self.vec4)
    def fconv(self, t, a): return self.ins("OpFConvert", a, rt=t)
    def bitcast(self, t, a): return self.ins("OpBitcast", a, rt=t)
    def utof(self, a): return self.ins("OpConvertUToF", a, rt=self.f32)                     # u32 -> f32
    def construct(self, t, *xs): return self.ins("OpCompositeConstruct", *xs, rt=t)
    def extract(self, t, v, i): return self.ins("OpCompositeExtract", v, i, rt=t)
    # cooperative matrices (Vulkan memory model operands exactly as the reference compiler emits them)
    def cm_load(self, mat_t, p, colmajor, stride):
        mask = G.enum("MemoryAccess", "MakePointerVisible") | G.enum("MemoryAccess", "NonPrivatePointer")
        return self.ins("OpCooperativeMatrixLoadKHR", p, self.ci(1 if colmajor else 0), stride, mask, self.cu(2), rt=mat_t)
    def cm_store(self, p, mat, colmajor, stride):
        mask = G.enum("MemoryAccess", "MakePointerAvailable") | G.enum("MemoryAccess", "NonPrivatePointer")
        self.ins("OpCooperativeMatrixStoreKHR", p, mat, self.ci(1 if colmajor else 0), stride, mask, self.cu(2))
    def cm_muladd(self, acc_t, a, b, c): return self.ins("OpCooperativeMatrixMulAddKHR", a, b, c, rt=acc_t)
    def barrier_workgroup(self): self.ins("OpControlBarrier", self.cu(2), self.cu(2), self.cu(264))    # AcquireRelease | WorkgroupMemory
    def barrier_subgroup(self): self.ins("OpControlBarrier", self.cu(3), self.cu(3), self.cu(3400))    # what the reference compiler emits for subgroupBarrier()
    # structured control flow
    def if_(self, cond):
        """usage: t, merge = e.if_(c); ... e.branch(merge); e.start_block(merge)"""
        t = self.new_label_id(); merge = self.new_label_id()
        self.ins("OpSelectionMerge", merge, 0); self.branch_cond(cond, t, merge); self.start_block(t); return t, merge
    def if_else(self, cond):
        t = self.new_label_id(); f = self.new_label_id(); merge = self.new_label_id()
        self.ins("OpSelectionMerge", merge, 0); self.branch_cond(cond, t, f); self.start_block(t); return t, f, merge
    def loop(self, cond_fn, body_fn, step_fn):
        """header -> cond -> body -> continue(step) -> header; merge after.  cond_fn() returns a bool id."""
        header, condb, body, cont, merge = (self.new_label_id() for _ in range(5))
        self.branch(header); self.start_block(header)
        self.ins("OpLoopMerge", merge, cont, 0); self.branch(condb)
        self.start_block(condb); c = cond_fn(); self.branch_cond(c, body, merge)
        self.start_block(body); self.loops.append((merge, cont)); body_fn(); self.loops.pop(); self.branch(cont)
        self.start_block(cont); step_fn(); self.branch(header)
        self.start_block(merge)
    def finish(self, name="main"):
        self.ins("OpReturn")
        m = self.m
        m.ins(m.entries, "OpEntryPoint", G.enum("ExecutionModel", "GLCompute"), self.fn_id, name, *self.interface)
        m.ins(m.modes, "OpExecutionMode", self.fn_id, G.enum("ExecutionMode", "LocalSize"), *self.local_size)
        m.funcs.append((5 << 16) | G.opcode("OpFunction")); m.funcs += [self.void, self.fn_id, 0, self.fn_type]
        first = True
        for lid, words in self.blocks:
            m.funcs.append((2 << 16) | G.opcode("OpLabel")); m.funcs.append(lid)
            if first:   # the entry block starts with the OpVariable declarations
                for pt, vid, init in self.locals:
                    ops = [pt, vid, G.enum("StorageClass", "Function")] + ([init] if init is not None else [])
                    m.funcs.append(((len(ops) + 1) << 16) | G.opcode("OpVariable")); m.funcs += ops
                first = False
            m.funcs += words
        m.funcs.append((1 << 16) | G.opcode("OpFunctionEnd"))

# ======================================================================= the pack module
def build_pack():
    """binding 0 X (f32, M x F), binding 1 O (fp8, M x Kpad); push {u32 M, u32 F, u32 Kpad, f32 inv}; 256 elements a workgroup, columns >= F are zero"""
    caps = ["Shader", "Float8EXT", "StorageBuffer8BitAccess", "VulkanMemoryModel"]
    e = E((256, 1, 1), caps, ["SPV_EXT_float8"])
    gid = e.builtin("GlobalInvocationId", e.uvec3)
    pc = e.push_block([e.u32, e.u32, e.u32, e.f32])                                              # M, F, Kpad, inv
    X = e.buffer(0, e.f32, 4, "X"); O = e.buffer(1, e.f8, 1, "O")
    e.begin()
    i = e.load(e.u32, e.ac(e.ptr("Input", e.u32), gid, e.cu(0)))
    M = e.load(e.u32, e.ac(e.ptr("PushConstant", e.u32), pc, e.ci(0))); F = e.load(e.u32, e.ac(e.ptr("PushConstant", e.u32), pc, e.ci(1)))
    Kpad = e.load(e.u32, e.ac(e.ptr("PushConstant", e.u32), pc, e.ci(2)))
    inv = e.load(e.f32, e.ac(e.ptr("PushConstant", e.f32), pc, e.ci(3)))
    t, merge = e.if_(e.uge(i, e.mul(M, Kpad))); e.ins("OpReturn"); e.start_block(merge)     # elements past the end of the matrix
    r = e.udiv(i, Kpad); c = e.umod(i, Kpad)
    vv = e.var(e.f32)
    t, f, m2 = e.if_else(e.ult(c, F))
    x = e.load(e.f32, e.ac(e.ptr("StorageBuffer", e.f32), X, e.ci(0), e.add(e.mul(r, F), c))); e.set(vv, e.fmul(e.f32, x, inv)); e.branch(m2)
    e.start_block(f); e.set(vv, e.cf(0.0)); e.branch(m2)
    e.start_block(m2)
    v = e.fclamp(e.f32, e.get(e.f32, vv), e.cf(-448.0), e.cf(448.0))
    e.store(e.ac(e.ptr("StorageBuffer", e.f8), O, e.ci(0), i), e.fconv(e.f8, v))
    e.finish(); return e.m

# ======================================================================= the fp8 GEMM
def build_gemm():
    """buffers: 0 A (fp8, M x K), 1 W (fp8, N x K), 2 bias (f32, N), 3 fp8 out (mode 0), 4 f32 out (mode 1), 5 amax words (mode 0);
    push {u32 M, N, K, mode; f32 os, inv_next; u32 fmamode, amax_word}; dispatch (N / 128, M / 128).
    mode 1: out = fma(acc, os, bias) as f32.  mode 0: relu, then the workgroup's max (before * inv_next) is atomically max-ed into word [amax_word] of
    buffer 5 (values >= 0, so the float bits order as integers), and the fp8 output is clamp(relu * inv_next, +-448)."""
    BM, BN, BK, ROWV = 128, 128, 128, 9          # padded shared row = 144 B = 9 uvec4
    caps = ["Shader", "Float16", "GroupNonUniform", "GroupNonUniformShuffle", "Float8EXT", "Float8CooperativeMatrixEXT", "VulkanMemoryModel", "CooperativeMatrixKHR"]
    exts = ["SPV_EXT_float8", "SPV_KHR_cooperative_matrix"]
    e = E((256, 1, 1), caps, exts)
    lid = e.builtin("LocalInvocationId", e.uvec3); sgid = e.builtin("SubgroupId", e.u32); lane_v = e.builtin("SubgroupLocalInvocationId", e.u32); wgid = e.builtin("WorkgroupId", e.uvec3)
    pc = e.push_block([e.u32, e.u32, e.u32, e.u32, e.f32, e.f32, e.u32, e.u32])   # M N K mode os inv_next fmamode amax_word
    A = e.buffer(0, e.uvec4, 16, "A"); W = e.buffer(1, e.uvec4, 16, "W"); Bias = e.buffer(2, e.vec4, 16, "Bias")
    O8 = e.buffer(3, e.f8vec4, 4, "O8"); O32 = e.buffer(4, e.vec4, 16, "O32")
    AM = e.buffer(5, e.u32, 4, "amax")
    As = e.shared(e.uvec4, BM * ROWV, "As"); Bs = e.shared(e.uvec4, BN * ROWV, "Bs")
    A32 = e.coopmat(e.f32, 16, 16, 2); A16 = e.coopmat(e.f16, 16, 16, 2)
    MA = e.coopmat(e.f8, 16, 32, 0); MB = e.coopmat(e.f8, 32, 16, 1)
    pWG = e.ptr("Workgroup", e.uvec4); pSB4 = e.ptr("StorageBuffer", e.uvec4); pPCu = e.ptr("PushConstant", e.u32); pPCf = e.ptr("PushConstant", e.f32)
    e.begin()
    tid = e.load(e.u32, e.ac(e.ptr("Input", e.u32), lid, e.cu(0))); sg = e.load(e.u32, sgid); lane = e.load(e.u32, lane_v)
    wm = e.shr(sg, e.cu(1)); wn = e.band(sg, e.cu(1))
    row0 = e.mul(e.load(e.u32, e.ac(e.ptr("Input", e.u32), wgid, e.cu(1))), e.cu(BM)); col0 = e.mul(e.load(e.u32, e.ac(e.ptr("Input", e.u32), wgid, e.cu(0))), e.cu(BN))
    N = e.load(e.u32, e.ac(pPCu, pc, e.ci(1))); K = e.load(e.u32, e.ac(pPCu, pc, e.ci(2))); mode = e.load(e.u32, e.ac(pPCu, pc, e.ci(3)))
    os_ = e.load(e.f32, e.ac(pPCf, pc, e.ci(4))); inv_next = e.load(e.f32, e.ac(pPCf, pc, e.ci(5)))
    K16 = e.shr(K, e.cu(4))
    a32 = {(im, jn): e.var(A32, e.cmat0(A32, e.cf(0.0))) for im in range(2) for jn in range(4)}
    a16 = {(im, jn): e.var(A16, e.cmat0(A16, e.ch0())) for im in range(2) for jn in range(4)}
    pa = [e.var(e.uvec4) for _ in range(4)]; pb = [e.var(e.uvec4) for _ in range(4)]
    # per-thread piece coordinates for the 4 loads of a slab: cidx = tid + i*256, r = cidx >> 3, kk = (cidx & 7) << 4
    pieces = []
    for i in range(4):
        cidx = e.add(tid, e.cu(i * 256)); r = e.shr(cidx, e.cu(3)); kk = e.shl(e.band(cidx, e.cu(7)), e.cu(4))
        pieces.append((r, kk, e.add(e.mul(r, e.cu(ROWV)), e.shr(kk, e.cu(4))), e.mul(e.add(row0, r), K16), e.mul(e.add(col0, r), K16)))
    def gload(base, rowK16, gk):
        """A/W piece at global k = gk (16-byte units), zero beyond K"""
        idx = e.add(rowK16, e.shr(gk, e.cu(4)))
        v = e.var(e.uvec4)
        t, f, m2 = e.if_else(e.ult(gk, K))
        e.set(v, e.load(e.uvec4, e.ac(pSB4, base, e.ci(0), idx))); e.branch(m2)
        e.start_block(f); e.set(v, e.cuvec4_0()); e.branch(m2)
        e.start_block(m2); return e.get(e.uvec4, v)
    # slab 0 straight into shared memory
    for (r, kk, sidx, aK, wK) in pieces:
        e.store(e.ac(pWG, As, sidx), gload(A, aK, kk)); e.store(e.ac(pWG, Bs, sidx), gload(W, wK, kk))
    e.barrier_workgroup()
    kb = e.var(e.u32); kt = e.var(e.u32); e.set(kb, e.cu(0))
    def body():
        kbv = e.get(e.u32, kb); more = e.ult(e.add(kbv, e.cu(BK)), K)
        t, merge = e.if_(more)
        for i, (r, kk, sidx, aK, wK) in enumerate(pieces):
            gk = e.add(e.add(kbv, e.cu(BK)), kk); e.set(pa[i], gload(A, aK, gk)); e.set(pb[i], gload(W, wK, gk))
        e.branch(merge); e.start_block(merge)
        for k_ in a16: e.set(a16[k_], e.cmat0(A16, e.ch0()))
        kts = e.umin(e.cu(4), e.shr(e.sub(K, kbv), e.cu(5)))
        for kt_ in range(4):                    # the block's k tiles as four guarded steps (K is a runtime value)
            tk_, mk_ = e.if_(e.ult(e.cu(kt_), kts))
            k2 = e.cu(2 * kt_); ma = []
            for im in range(2):
                off = e.add(e.mul(e.add(e.mul(wm, e.cu(32)), e.cu(im * 16)), e.cu(ROWV)), k2)
                ma.append(e.cm_load(MA, e.ac(pWG, As, off), False, e.cu(ROWV)))
            for jn in range(4):
                off = e.add(e.mul(e.add(e.mul(wn, e.cu(64)), e.cu(jn * 16)), e.cu(ROWV)), k2)
                mb = e.cm_load(MB, e.ac(pWG, Bs, off), True, e.cu(ROWV))
                for im in range(2): e.set(a16[(im, jn)], e.cm_muladd(A16, ma[im], mb, e.get(A16, a16[(im, jn)])))
            e.branch(mk_); e.start_block(mk_)
        for k_ in a32: e.set(a32[k_], e.fadd(A32, e.get(A32, a32[k_]), e.fconv(A32, e.get(A16, a16[k_]))))
        e.barrier_workgroup()
        t, merge = e.if_(more)
        for i, (r, kk, sidx, aK, wK) in enumerate(pieces):
            e.store(e.ac(pWG, As, sidx), e.get(e.uvec4, pa[i])); e.store(e.ac(pWG, Bs, sidx), e.get(e.uvec4, pb[i]))
        e.barrier_workgroup(); e.branch(merge); e.start_block(merge)
    e.loop(lambda: e.ult(e.get(e.u32, kb), K), body, lambda: e.set(kb, e.add(e.get(e.u32, kb), e.cu(BK))))
    # epilogue: 4 rounds of 16 x 32 per subgroup staged in the free A region
    ebase = e.mul(sg, e.cu(128)); osv = e.construct(e.vec4, os_, os_, os_, os_)
    is_hidden = e.ueq(mode, e.cu(0))
    amax_word = e.load(e.u32, e.ac(pPCu, pc, e.ci(7)))
    mx = e.var(e.f32); e.set(mx, e.cf(0.0))       # this thread's max of the relu'd hidden values (before * inv_next)
    for im in range(2):
        for h in range(2):
            e.cm_store(e.ac(pWG, As, ebase), e.get(A32, a32[(im, 2 * h)]), False, e.cu(8))
            e.cm_store(e.ac(pWG, As, e.add(ebase, e.cu(4))), e.get(A32, a32[(im, 2 * h + 1)]), False, e.cu(8))
            e.barrier_subgroup()
            for step in range(4):
                r = e.add(e.shr(lane, e.cu(3)), e.cu(step * 4)); c0 = e.mul(e.band(lane, e.cu(7)), e.cu(4))
                col = e.add(e.add(e.add(col0, e.mul(wn, e.cu(64))), e.cu(h * 32)), c0)
                orow = e.add(e.add(e.add(row0, e.mul(wm, e.cu(32))), e.cu(im * 16)), r)
                raw = e.load(e.uvec4, e.ac(pWG, As, e.add(e.add(ebase, e.mul(r, e.cu(8))), e.shr(c0, e.cu(2)))))
                acc = e.bitcast(e.vec4, raw)
                bv = e.load(e.vec4, e.ac(e.ptr("StorageBuffer", e.vec4), Bias, e.ci(0), e.shr(col, e.cu(2))))
                v = e.fma(e.vec4, acc, osv, bv)
                oidx = e.shr(e.add(e.mul(orow, N), col), e.cu(2))
                t, f, m2 = e.if_else(is_hidden)
                vr = e.fmax(e.vec4, v, e.cvec4(0.0))
                m4 = e.fmax(e.f32, e.fmax(e.f32, e.extract(e.f32, vr, 0), e.extract(e.f32, vr, 1)), e.fmax(e.f32, e.extract(e.f32, vr, 2), e.extract(e.f32, vr, 3)))
                e.set(mx, e.fmax(e.f32, e.get(e.f32, mx), m4))
                v8 = e.fclamp(e.vec4, e.vts(vr, inv_next), e.cvec4(-448.0), e.cvec4(448.0))
                comps = [e.fconv(e.f8, e.extract(e.f32, v8, i)) for i in range(4)]
                e.store(e.ac(e.ptr("StorageBuffer", e.f8vec4), O8, e.ci(0), oidx), e.construct(e.f8vec4, *comps)); e.branch(m2)
                e.start_block(f); e.store(e.ac(e.ptr("StorageBuffer", e.vec4), O32, e.ci(0), oidx), v); e.branch(m2)
                e.start_block(m2)
            e.barrier_subgroup()
    # the hidden layer's amax: the subgroup max by explicit shuffles (max is order-free), lane 0 of each subgroup atomically maxes the float bits
    t, m2 = e.if_(is_hidden)
    a = e.get(e.f32, mx)
    for o in (16, 8, 4, 2, 1): a = e.fmax(e.f32, a, e.ins("OpGroupNonUniformShuffleXor", e.cu(3), a, e.cu(o), rt=e.f32))
    t0, m0 = e.if_(e.ueq(lane, e.cu(0)))
    e.ins("OpAtomicUMax", e.ac(e.ptr("StorageBuffer", e.u32), AM, e.ci(0), amax_word), e.cu(1), e.cu(0), e.bitcast(e.u32, a), rt=e.u32)
    e.branch(m0); e.start_block(m0)
    e.branch(m2); e.start_block(m2)
    e.finish(); return e.m
