#!/usr/bin/env python3
r"""
gen_spirv.py -- OUR OWN SPIR-V emitter for the production shaders of the Vulkan track (the user's toolchain rule):
no GLSL, no glslang; the shaders are written against a small builder on top of spv.py and emitted straight to
SPIR-V.  Every opcode, enumerant and layout rule comes from the published grammar (documentation); every design
choice (tiles, chunking, epilogue) is the one already gated in shaders\gen_shaders.py.

Emits:  bin_ours\coder_pack.spv        fp32 features -> fp8 (v = x * inv, clamp +-448)
        bin_ours\coder_gemm_fast4.spv  the production GEMM (128x128 tile, 8 subgroups, shared-memory slabs of one chunk,
                                       register prefetch, staged epilogue), the coder's determinism plan exactly
Gate: the same byte compare against gcoder --run-image (vkrun coder ... with SHADERS=bin_ours), the same rate test.

usage: python gen_spirv.py            (writes bin_ours\*.spv and dis_ours\*.txt, our disassembly of our modules)
"""
import os, sys, struct
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from spv import Module, G, disassemble

class E:
    """the builder: types, constants, globals, one entry function with structured control flow"""
    WINDOWS = False   # STEP 9W (2026-10-06): True = every heap view is a descriptor ARRAY of 8 windows of 2^31 bytes; an access chain into a view splits its element index -- the window = index >> (31 - log2 of the view's stride), the offset = the low bits, both NonUniform -- and chains [window, member 0, offset]; the caller adds the capabilities StorageBufferArrayDynamicIndexing, ShaderNonUniform, StorageBufferArrayNonUniformIndexing; False = every module as before
    WIN_GB = 4 if os.environ.get("VKW_WIN_GB", "2") == "4" else 2   # THE 4 GB WINDOWS (2026-12-02, the row "windows of 4,032 MB"): VKW_WIN_GB=4 at generation time = a window STRIDE of 2^32 bytes of the address space (the split still a shift: every view's shift one more; the byte view's shift 32 = window 0 and the whole u32 index as the offset), the host's buffer per window 4,032 MB (under maxStorageBufferRange 4095 MB); unset = 2: the 2^31 windows, every module byte-identical to before
    WIDE_INDEX = False   # STEP 9 (2026-10-06): True = every OpAccessChain into a StorageBuffer runtime array takes its element index widened to 64 bits (OpUConvert) and the entry point declares the execution mode Shader64BitIndexingEXT (the caller adds the capability and the extension SPV_EXT_shader_64bit_indexing): the byte offset beyond 4 GB is computed in 64 bits by VK_EXT_shader_64bit_indexing's rule; False = every module as before
    def __init__(self, local_size, caps, exts, device_scope=False):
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
        self.functions = []; self._fn_saved = None   # FUNCTIONS (2026-10-05 late, the road's step 5 part 2's footprint tool): callable functions with scalar parameters beside the entry function (func_begin / func_end / call)
        self.np_access = False           # True: StorageBuffer loads/stores carry NonPrivatePointer (the Vulkan memory model's non-private accesses, made available /
        self.sc_of_ptr = {}; self.sc_of_id = {}; self.view_shift = {}   # visible by device-scope release/acquire inside ONE dispatch: the software grid barrier); default off = every module as before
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
    def ptr(self, sc, t):
        p = self.m.type("OpTypePointer", G.enum("StorageClass", sc), t); self.sc_of_ptr[p] = sc; return p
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
        vt = self.m.type("OpTypeArray", st, self.cu(8)) if self.WINDOWS else st   # STEP 9W: the view as an ARRAY of 8 windows (descriptorCount 8 on the host)
        v = self.m.ins(self.m.types, "OpVariable", G.enum("StorageClass", "StorageBuffer"), result=True, result_type=self.ptr("StorageBuffer", vt)); self.view_shift[v] = {1: 31, 2: 30, 4: 29, 16: 27}[stride] + (1 if self.WIN_GB == 4 else 0)   # STEP 9W: the window shift of this view's index (a window = 2^31 bytes; 2^32 under VKW_WIN_GB=4, where the byte view's shift 32 means window 0)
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
    def label(self):
        b = [self.m.id(), []]; self.blocks.append(b); self.cur = b; return b[0]
    def new_label_id(self): return self.m.id()
    def start_block(self, lid):
        b = [lid, []]; self.blocks.append(b); self.cur = b
    def branch(self, lid): self.ins("OpBranch", lid)
    def branch_cond(self, c, t, f): self.ins("OpBranchConditional", c, t, f)
    def load(self, t, p):
        if self.np_access and self.sc_of_id.get(p) == "StorageBuffer": return self.ins("OpLoad", p, G.enum("MemoryAccess", "NonPrivatePointer"), rt=t)
        return self.ins("OpLoad", p, rt=t)
    def store(self, p, v):
        if self.np_access and self.sc_of_id.get(p) == "StorageBuffer": self.ins("OpStore", p, v, G.enum("MemoryAccess", "NonPrivatePointer"))
        else: self.ins("OpStore", p, v)
    def ac(self, ptr_t, base, *idx):
        if self.WIDE_INDEX and len(idx) == 2 and self.sc_of_ptr.get(ptr_t) == "StorageBuffer": idx = (idx[0], self.ins("OpUConvert", idx[1], rt=self.m.type("OpTypeInt", 64, 0)))   # STEP 9: the runtime array's index as 64 bits
        if self.WINDOWS and len(idx) == 2 and base in self.view_shift:   # STEP 9W: the window from the index's top bits, the offset from its low bits (both NonUniform), the chain [window, member 0, offset]
            s = self.view_shift[base]
            if s >= 32: win = self.cu(0); off = idx[1]   # the 4 GB windows: a byte view's u32 index never leaves window 0 (a shift by 32 is undefined in SPIR-V); the window a constant, no NonUniform on it
            else: win = self.shr(idx[1], self.cu(s)); off = self.band(idx[1], self.cu((1 << s) - 1)); self.m.decorate(win, "NonUniform")
            r = self.ins("OpAccessChain", base, win, idx[0], off, rt=ptr_t); self.m.decorate(r, "NonUniform"); self.sc_of_id[r] = self.sc_of_ptr.get(ptr_t); return r
        r = self.ins("OpAccessChain", base, *idx, rt=ptr_t); self.sc_of_id[r] = self.sc_of_ptr.get(ptr_t); return r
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
    def ftou(self, a): return self.ins("OpConvertFToU", a, rt=self.u32)                     # a non-negative integer held in an f32 (a digit column) -> u32
    def utof(self, a): return self.ins("OpConvertUToF", a, rt=self.f32)                     # u32 -> f32 (a digit written into a logits column)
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
    def barrier(self, exec_scope, mem_scope, sem): self.ins("OpControlBarrier", self.cu(exec_scope), self.cu(mem_scope), self.cu(sem))   # any scopes / semantics (the worker's gbar: 2, 1, 24904)
    def memory_barrier(self, mem_scope, sem): self.ins("OpMemoryBarrier", self.cu(mem_scope), self.cu(sem))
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
    # ---- functions beside the entry function (2026-10-05 late): a function with scalar (value) parameters, returning nothing, called with e.call.
    # Inside func_begin .. func_end every e.ins / e.var / e.if_ / e.loop goes into the function; module-level globals (buffers, shared arrays,
    # builtins) are usable, but NO SSA value of the caller is: pass it as a parameter or recompute it (the structure check reports a use of
    # another function's value). Functions do not nest. Their bodies are emitted before the entry function.
    def func_begin(self, param_types, name=None):
        """returns (fn_id, [parameter ids]); the body follows until func_end()"""
        assert self._fn_saved is None, "functions do not nest"
        fn = dict(fn_id=self.m.id(), fn_type=self.m.type("OpTypeFunction", self.void, *param_types), params=[(t, self.m.id()) for t in param_types], blocks=[], locals=[], loops=[], entry=self.m.id())
        if name: self.m.name(fn["fn_id"], name)
        self._fn_saved = (self.blocks, self.locals, self.cur, self.loops)
        self.blocks, self.locals, self.loops = fn["blocks"], fn["locals"], fn["loops"]
        self.cur = [fn["entry"], []]; self.blocks.append(self.cur); self.functions.append(fn)
        return fn["fn_id"], [p for _, p in fn["params"]]
    def func_end(self):
        assert self._fn_saved is not None, "func_end without func_begin"
        self.ins("OpReturn")
        self.blocks, self.locals, self.cur, self.loops = self._fn_saved; self._fn_saved = None
    def call(self, fn_id, *args):
        """OpFunctionCall of a void function (the call carries a result id of type void, as the grammar requires)"""
        return self.ins("OpFunctionCall", fn_id, *args, rt=self.void)
    def _emit_function(self, fn_id, fn_type, params, blocks, locals_):
        m = self.m
        m.funcs.append(((5) << 16) | G.opcode("OpFunction")); m.funcs += [self.void, fn_id, 0, fn_type]
        for pt, pid in params: m.funcs.append((3 << 16) | G.opcode("OpFunctionParameter")); m.funcs += [pt, pid]
        first = True
        for lid, words in blocks:
            m.funcs.append((2 << 16) | G.opcode("OpLabel")); m.funcs.append(lid)
            if first:   # the entry block starts with the OpVariable declarations
                for pt, vid, init in locals_:
                    ops = [pt, vid, G.enum("StorageClass", "Function")] + ([init] if init is not None else [])
                    m.funcs.append(((len(ops) + 1) << 16) | G.opcode("OpVariable")); m.funcs += ops
                first = False
            m.funcs += words
        m.funcs.append((1 << 16) | G.opcode("OpFunctionEnd"))
    def finish(self, name="main"):
        assert self._fn_saved is None, "finish inside a function"
        self.ins("OpReturn")
        m = self.m
        m.ins(m.entries, "OpEntryPoint", G.enum("ExecutionModel", "GLCompute"), self.fn_id, name, *self.interface)
        m.ins(m.modes, "OpExecutionMode", self.fn_id, G.enum("ExecutionMode", "LocalSize"), *self.local_size)
        if self.WIDE_INDEX: m.ins(m.modes, "OpExecutionMode", self.fn_id, G.enum("ExecutionMode", "Shader64BitIndexingEXT"))   # STEP 9: 64-bit indexing requested for this entry point
        for fn in self.functions: self._emit_function(fn["fn_id"], fn["fn_type"], fn["params"], fn["blocks"], fn["locals"])
        self._emit_function(self.fn_id, self.fn_type, [], self.blocks, self.locals)   # the entry function: the same layout as before (byte-identical with no functions)

# ======================================================================= the device-side scales (the exact port, §6 item 9: the CUDA worker's rule g_am_scale on the device)
def _scale_builder(local_size, caps, exts):
    from gen_math import EM                     # imported here: gen_math imports this module (the base builder) at load time
    return EM(local_size, caps, exts)
def scale_of(e, m_bits):
    """sc = m > 1e-20 ? m / 8 : 1 from the float bits of an amax word (the host's rule in vkcoder.cpp / vkrun.cpp, gcoder_multi.cuh's g_am_scale with
    the target 8): m / 8 is m * 0.125 exactly (a power of two, m normal), so one NoContraction multiply reproduces the host's IEEE division"""
    m = e.bitcast(e.f32, m_bits)
    return e.select(e.f32, e.fgt(m, e.cf(1e-20)), e.fmul_nc(e.f32, m, e.cf(0.125)), e.cf(1.0))
def inv_of(e, sc): return e.ieee_div(e.cf(1.0), sc)       # 1 / sc: the host's IEEE division = div.rn, our ieee_div is bit-identical to it (V5)

# ======================================================================= the pack shader
def _off(e, base, idx): return idx if base is None else e.add(base, idx)   # a job's base inside a shared heap view (None = the standalone module's own buffer)

def emit_pack_elem(e, P):
    """one element of the pack: P.i (the element), P.M, P.F, P.Kpad, P.inv (SSA), P.X / P.O (buffers, with P.X_base / P.O_base element bases or None),
    P.skip(cond) = how an out-of-range element leaves (OpReturn standalone; a vwg continue in the worker).  The instruction order of the gated module."""
    i = P.i
    P.skip(e.uge(i, e.mul(P.M, P.Kpad)))
    r = e.udiv(i, P.Kpad); c = e.umod(i, P.Kpad)
    vv = e.var(e.f32)
    t, f, m2 = e.if_else(e.ult(c, P.F))
    XS = getattr(P, "XS", None)
    if XS is None: XS = P.F                        # the input row stride: the feature count (the coder, the standalone module: the same SSA value, the same bytes); a compiled stage reads the previous stage's logits in place with XS = 512
    x = P.load_x(r, c) if getattr(P, "load_x", None) else e.load(e.f32, e.ac(e.ptr("StorageBuffer", e.f32), P.X, e.ci(0), _off(e, P.X_base, e.add(e.mul(r, XS), c)))); e.set(vv, e.fmul(e.f32, x, P.inv)); e.branch(m2)
    e.start_block(f); e.set(vv, e.cf(0.0)); e.branch(m2)
    e.start_block(m2)
    v = e.fclamp(e.f32, e.get(e.f32, vv), e.cf(-448.0), e.cf(448.0))
    e.store(e.ac(e.ptr("StorageBuffer", e.f8), P.O, e.ci(0), _off(e, P.O_base, i)), e.fconv(e.f8, v))

class Args:
    def __init__(self, **kw): self.__dict__.update(kw)

def build_pack(device_scale=False):
    """device_scale: coder_pack_s — binding 2 = the scale words, push word 3 = the word index of the input's amax (the features job's am_x) in
    place of the host-computed inv; everything else identical"""
    caps = ["Shader", "Float8EXT", "StorageBuffer8BitAccess", "VulkanMemoryModel"]
    e = _scale_builder((256, 1, 1), caps, ["SPV_EXT_float8"]) if device_scale else E((256, 1, 1), caps, ["SPV_EXT_float8"])
    gid = e.builtin("GlobalInvocationId", e.uvec3)
    pc = e.push_block([e.u32, e.u32, e.u32, e.u32 if device_scale else e.f32])                    # M, F, Kpad, inv | sw_idx
    X = e.buffer(0, e.f32, 4, "X"); O = e.buffer(1, e.f8, 1, "O")
    SW = e.buffer(2, e.u32, 4, "sw") if device_scale else None
    e.begin()
    # (no loop counters here; the rule learned on the GEMM: never rely on a Function-variable initializer for a counter)
    i = e.load(e.u32, e.ac(e.ptr("Input", e.u32), gid, e.cu(0)))
    M = e.load(e.u32, e.ac(e.ptr("PushConstant", e.u32), pc, e.ci(0))); F = e.load(e.u32, e.ac(e.ptr("PushConstant", e.u32), pc, e.ci(1)))
    Kpad = e.load(e.u32, e.ac(e.ptr("PushConstant", e.u32), pc, e.ci(2)))
    if device_scale:
        sw_idx = e.load(e.u32, e.ac(e.ptr("PushConstant", e.u32), pc, e.ci(3)))
        inv = inv_of(e, scale_of(e, e.load(e.u32, e.ac(e.ptr("StorageBuffer", e.u32), SW, e.ci(0), sw_idx))))
    else: inv = e.load(e.f32, e.ac(e.ptr("PushConstant", e.f32), pc, e.ci(3)))
    def skip(cond): t, merge = e.if_(cond); e.ins("OpReturn"); e.start_block(merge)
    emit_pack_elem(e, Args(i=i, M=M, F=F, Kpad=Kpad, inv=inv, X=X, O=O, X_base=None, O_base=None, skip=skip))
    e.finish(); return e.m

# ======================================================================= the production GEMM (fast4)
EWC_GS = os.environ.get("GEN_SPIRV_EW_COST") == "1"   # STEP 22k (2026-10-07): the cost form of the abandon reads on the coder's own GEMM kernels (_ewc)

def build_gemm(device_scale=False):
    """device_scale: coder_gemm_fast4s — four more push words {sw_in, sw_next, sW bits, flags}: with flags bit 0 the layer's os = sc(amax[sw_in]) * sW and
    inv_next = 1 / sc(amax[sw_next]) (1.0 when sw_next = 0xFFFFFFFF) are computed from the scale words in binding 5 (the same buffer the epilogue's amax
    atomics write), so the delayed scales never pass through the host; the loop and the epilogue are the gated ones"""
    BM, BN, BK, ROWV = 128, 128, 128, 9          # padded shared row = 144 B = 9 uvec4
    caps = ["Shader", "Float16", "GroupNonUniform", "GroupNonUniformShuffle", "Float8EXT", "Float8CooperativeMatrixEXT", "VulkanMemoryModel", "CooperativeMatrixKHR"]
    exts = ["SPV_EXT_float8", "SPV_KHR_cooperative_matrix"]
    e = _scale_builder((256, 1, 1), caps, exts) if device_scale else E((256, 1, 1), caps, exts)
    lid = e.builtin("LocalInvocationId", e.uvec3); sgid = e.builtin("SubgroupId", e.u32); lane_v = e.builtin("SubgroupLocalInvocationId", e.u32); wgid = e.builtin("WorkgroupId", e.uvec3)
    pc = e.push_block([e.u32, e.u32, e.u32, e.u32, e.f32, e.f32, e.u32, e.u32] + ([e.u32, e.u32, e.u32, e.u32] if device_scale else []))   # M N K mode os inv_next fmamode amax_word [sw_in sw_next sW flags]
    A = e.buffer(0, e.uvec4, 16, "A"); W = e.buffer(1, e.uvec4, 16, "W"); Bias = e.buffer(2, e.vec4, 16, "Bias")
    O8 = e.buffer(3, e.f8vec4, 4, "O8"); O32 = e.buffer(4, e.vec4, 16, "O32")
    AM = e.buffer(5, e.u32, 4, "amax")            # the hidden layer's activation amax (the encode's DELAYED scale for the next layer): the coder's
                                                  # epilogue rule (gcoder_pipeline.cuh:389-393,427-439): max over the relu'd values BEFORE * inv_next,
                                                  # the warp max, one atomicMax of the float bits per workgroup into word [amax_word] (values >= 0)
    As = e.shared(e.uvec4, BM * ROWV, "As"); Bs = e.shared(e.uvec4, BN * ROWV, "Bs")
    ewf = e.shared(e.u32, 1, "ew_flag") if EWC_GS else None   # STEP 22k: the cost form's shared flag
    A32 = e.coopmat(e.f32, 16, 16, 2); A16 = e.coopmat(e.f16, 16, 16, 2)
    MA = e.coopmat(e.f8, 16, 32, 0); MB = e.coopmat(e.f8, 32, 16, 1)
    pWG = e.ptr("Workgroup", e.uvec4); pSB4 = e.ptr("StorageBuffer", e.uvec4); pPCu = e.ptr("PushConstant", e.u32); pPCf = e.ptr("PushConstant", e.f32)
    e.begin()
    tid = e.load(e.u32, e.ac(e.ptr("Input", e.u32), lid, e.cu(0))); sg = e.load(e.u32, sgid); lane = e.load(e.u32, lane_v)
    wm = e.shr(sg, e.cu(1)); wn = e.band(sg, e.cu(1))
    row0 = e.mul(e.load(e.u32, e.ac(e.ptr("Input", e.u32), wgid, e.cu(1))), e.cu(BM)); col0 = e.mul(e.load(e.u32, e.ac(e.ptr("Input", e.u32), wgid, e.cu(0))), e.cu(BN))
    N = e.load(e.u32, e.ac(pPCu, pc, e.ci(1))); K = e.load(e.u32, e.ac(pPCu, pc, e.ci(2))); mode = e.load(e.u32, e.ac(pPCu, pc, e.ci(3)))
    os_ = e.load(e.f32, e.ac(pPCf, pc, e.ci(4))); inv_next = e.load(e.f32, e.ac(pPCf, pc, e.ci(5)))
    if device_scale:
        sw_in = e.load(e.u32, e.ac(pPCu, pc, e.ci(8))); sw_next = e.load(e.u32, e.ac(pPCu, pc, e.ci(9))); sW = e.load(e.f32, e.ac(pPCf, pc, e.ci(10))); fl2 = e.load(e.u32, e.ac(pPCu, pc, e.ci(11)))
        pSBu = e.ptr("StorageBuffer", e.u32)
        os_v = e.var(e.f32); inv_v = e.var(e.f32); e.set(os_v, os_); e.set(inv_v, inv_next)
        td, md = e.if_(e.ueq(e.band(fl2, e.cu(1)), e.cu(1)))
        e.set(os_v, e.fmul_nc(e.f32, scale_of(e, e.load(e.u32, e.ac(pSBu, AM, e.ci(0), sw_in))), sW))           # os = sc_in * sW: the host's one float multiply
        tn, mn = e.if_(e.ueq(sw_next, e.cu(0xFFFFFFFF))); e.set(inv_v, e.cf(1.0)); e.branch(mn); e.start_block(mn)
        tn2, mn2 = e.if_(e.lnot(e.ueq(sw_next, e.cu(0xFFFFFFFF)))); e.set(inv_v, inv_of(e, scale_of(e, e.load(e.u32, e.ac(pSBu, AM, e.ci(0), sw_next))))); e.branch(mn2); e.start_block(mn2)
        e.branch(md); e.start_block(md)
        os_ = e.get(e.f32, os_v); inv_next = e.get(e.f32, inv_v)
    def amax_word_fn(): return e.load(e.u32, e.ac(pPCu, pc, e.ci(7)))
    if EWC_GS:   # STEP 22k: THE COST FORM -- the worker's abandon reads on the coder's own GEMM kernel: thread 0 atomically loads the amax word (Device scope, acquire) at the tile's start and every eighth k block and compares it with a tag the word never holds (0xFFFFFFFF); the loop's condition and the epilogue's guard read the shared flag: the same instructions as the worker's hooks, no effect on the result
        pWGu_ = e.ptr("Workgroup", e.u32); pSBu_ = e.ptr("StorageBuffer", e.u32)
        def ew_check_():
            tck_, mck_ = e.if_(e.ueq(tid, e.cu(0)))
            v_ = e.ins("OpAtomicLoad", e.ac(pSBu_, AM, e.ci(0), amax_word_fn()), e.cu(1), e.cu(0x4042), rt=e.u32)
            tm_, mm_ = e.if_(e.ueq(v_, e.cu(0xFFFFFFFF))); e.store(e.ac(pWGu_, ewf, e.cu(0)), e.cu(1)); e.branch(mm_); e.start_block(mm_)
            e.branch(mck_); e.start_block(mck_)
        def ew_start_():
            t0_, m0_ = e.if_(e.ueq(tid, e.cu(0))); e.store(e.ac(pWGu_, ewf, e.cu(0)), e.cu(0)); e.branch(m0_); e.start_block(m0_)
            ew_check_()
        def ew_live_():
            # Uniform callers: snapshot before the next block's thread-0 check can write.
            live_ = e.ueq(e.load(e.u32, e.ac(pWGu_, ewf, e.cu(0))), e.cu(0))
            e.barrier_workgroup()
            return live_
    emit_gemm_tile(e, Args(tid=tid, sg=sg, lane=lane, wm=wm, wn=wn, row0=row0, col0=col0, N=N, K=K, mode=mode, os_=os_, inv_next=inv_next, amax_word_fn=amax_word_fn,
                           A=A, W=W, Bias=Bias, O8=O8, O32=O32, AM=AM, A_base=None, W_base=None, Bias_base=None, O8_base=None, O32_base=None, AM_base=None,
                           As=As, Bs=Bs, A32=A32, A16=A16, MA=MA, MB=MB, pWG=pWG, pSB4=pSB4, ew_start=(ew_start_ if EWC_GS else None), ew_check=(ew_check_ if EWC_GS else None), ew_live=(ew_live_ if EWC_GS else None)))   # STEP 22k: the hooks alive under the cost flag alone
    e.finish(); return e.m

def emit_gemm_tile(e, G):
    """ONE 128x128 tile of the production GEMM (the gated loop and epilogue, instruction for instruction): G carries the SSA inputs — tid/sg/lane,
    wm/wn, row0/col0 (the tile's origin in rows and columns), N, K, mode (0 hidden, 1 logits), os_, inv_next, amax_word_fn() (returns the amax word
    index when the epilogue needs it), the six buffers with their element bases (None = the module's own buffer), the shared slabs As/Bs and the
    cooperative-matrix types.  The resident worker calls this per claimed tile with the values from the job slot (RESIDENT_WORKER_SPEC.md §4.5)."""
    BM, BN, BK, ROWV = 128, 128, 128, 9
    tid, lane, wm, wn, row0, col0, N, K, mode, os_, inv_next = G.tid, G.lane, G.wm, G.wn, G.row0, G.col0, G.N, G.K, G.mode, G.os_, G.inv_next
    A, W, Bias, O8, O32, AM, As, Bs, A32, A16, MA, MB, pWG, pSB4 = G.A, G.W, G.Bias, G.O8, G.O32, G.AM, G.As, G.Bs, G.A32, G.A16, G.MA, G.MB, G.pWG, G.pSB4
    K16 = e.shr(K, e.cu(4))
    a32 = {(im, jn): e.var(A32, e.cmat0(A32, e.cf(0.0))) for im in range(2) for jn in range(4)}
    a16 = {(im, jn): e.var(A16, e.cmat0(A16, e.ch0())) for im in range(2) for jn in range(4)}
    if getattr(G, "reset_acc", False):          # inside a tile LOOP (the resident worker) a variable's initializer ran once at entry: the accumulators start at zero for every tile here
        for k_ in a32: e.set(a32[k_], e.cmat0(A32, e.cf(0.0)))
    pa = [e.var(e.uvec4) for _ in range(4)]; pb = [e.var(e.uvec4) for _ in range(4)]
    # per-thread piece coordinates for the 4 loads of a slab: cidx = tid + i*256, r = cidx >> 3, kk = (cidx & 7) << 4
    pieces = []
    for i in range(4):
        cidx = e.add(tid, e.cu(i * 256)); r = e.shr(cidx, e.cu(3)); kk = e.shl(e.band(cidx, e.cu(7)), e.cu(4))
        pieces.append((r, kk, e.add(e.mul(r, e.cu(ROWV)), e.shr(kk, e.cu(4))), e.mul(e.add(row0, r), K16), e.mul(e.add(col0, r), K16)))
    def gload(base, bbase, rowK16, gk, is_weight=False):
        """A/W piece at global k = gk (16-byte units), zero beyond K"""
        idx = e.add(rowK16, e.shr(gk, e.cu(4)))
        v = e.var(e.uvec4)
        valid = e.ult(gk, K)
        weight_piece_live = getattr(G, "weight_piece_live", None)
        if is_weight and weight_piece_live is not None:
            valid = e.ins("OpLogicalAnd", valid, weight_piece_live(e.udiv(rowK16, K16), gk), rt=e.bool)
        t, f, m2 = e.if_else(valid)
        e.set(v, e.load(e.uvec4, e.ac(pSB4, base, e.ci(0), _off(e, bbase, idx)))); e.branch(m2)
        e.start_block(f); e.set(v, e.cuvec4_0()); e.branch(m2)
        e.start_block(m2); return e.get(e.uvec4, v)
    ew_start_, ew_check_, ew_live_ = getattr(G, "ew_start", None), getattr(G, "ew_check", None), getattr(G, "ew_live", None)   # STEP 22j: the worker's early-exit hooks (None = nothing emitted: the coder's modules unchanged)
    if ew_start_ is not None: ew_start_()
    # slab 0 straight into shared memory
    for (r, kk, sidx, aK, wK) in pieces:
        e.store(e.ac(pWG, As, sidx), gload(A, G.A_base, aK, kk)); e.store(e.ac(pWG, Bs, sidx), gload(W, G.W_base, wK, kk, True))
    e.barrier_workgroup()
    kb = e.var(e.u32); kt = e.var(e.u32); e.set(kb, e.cu(0))
    def body():
        kbv = e.get(e.u32, kb); more = e.ult(e.add(kbv, e.cu(BK)), K)
        if ew_check_ is not None: tk8_, mk8_ = e.if_(e.ueq(e.band(e.udiv(kbv, e.cu(BK)), e.cu(7)), e.cu(0))); ew_check_(); e.branch(mk8_); e.start_block(mk8_)   # STEP 22j: every eighth k block
        t, merge = e.if_(more)
        for i, (r, kk, sidx, aK, wK) in enumerate(pieces):
            gk = e.add(e.add(kbv, e.cu(BK)), kk); e.set(pa[i], gload(A, G.A_base, aK, gk)); e.set(pb[i], gload(W, G.W_base, wK, gk, True))
        e.branch(merge); e.start_block(merge)
        for k_ in a16: e.set(a16[k_], e.cmat0(A16, e.ch0()))
        kts = e.umin(e.cu(4), e.shr(e.sub(K, kbv), e.cu(5)))
        for kt_ in range(4):                    # the block's k tiles as four guarded steps (integration 20: K may be the job's value, not a constant; the loop bound was its cost)
            tk_, mk_ = e.if_(e.ult(e.cu(kt_), kts))
            k2 = e.cu(2 * kt_); ma = []
            for im in range(2):
                off = e.add(e.mul(e.add(e.mul(wm, e.cu(32)), e.cu(im * 16)), e.cu(ROWV)), k2)
                ma.append(e.cm_load(MA, e.ac(pWG, As, off), False, e.cu(ROWV)))
            for jn in range(4):
                weight_live = getattr(G, "weight_live", None)
                if weight_live is not None:
                    twt, mwt = e.if_(weight_live(e.add(col0, e.add(e.mul(wn, e.cu(64)), e.cu(jn * 16))), e.add(kbv, e.cu(kt_ * 32))))
                off = e.add(e.mul(e.add(e.mul(wn, e.cu(64)), e.cu(jn * 16)), e.cu(ROWV)), k2)
                mb = e.cm_load(MB, e.ac(pWG, Bs, off), True, e.cu(ROWV))
                for im in range(2): e.set(a16[(im, jn)], e.cm_muladd(A16, ma[im], mb, e.get(A16, a16[(im, jn)])))
                if weight_live is not None: e.branch(mwt); e.start_block(mwt)
            e.branch(mk_); e.start_block(mk_)
        for k_ in a32: e.set(a32[k_], e.fadd(A32, e.get(A32, a32[k_]), e.fconv(A32, e.get(A16, a16[k_]))))
        e.barrier_workgroup()
        t, merge = e.if_(more)
        for i, (r, kk, sidx, aK, wK) in enumerate(pieces):
            e.store(e.ac(pWG, As, sidx), e.get(e.uvec4, pa[i])); e.store(e.ac(pWG, Bs, sidx), e.get(e.uvec4, pb[i]))
        e.barrier_workgroup(); e.branch(merge); e.start_block(merge)
    e.loop(lambda: (e.ins("OpLogicalAnd", e.ult(e.get(e.u32, kb), K), ew_live_(), rt=e.bool) if ew_live_ is not None else e.ult(e.get(e.u32, kb), K)), body, lambda: e.set(kb, e.add(e.get(e.u32, kb), e.cu(BK))))   # STEP 22j: and not abandoned (STEP 22k: the base emitter has no land helper -- the worker's subclass does; OpLogicalAnd spelled out so the standalone kernel's cost form emits too)
    if ew_live_ is not None: tep_, mep_ = e.if_(ew_live_())   # STEP 22j: the epilogue (the staging, the stores, the amax) only for a live ticket
    # epilogue: 4 rounds of 16 x 32 per subgroup staged in the free A region
    ebase = e.mul(G.sg, e.cu(128)); osv = e.cvec4_of(os_) if hasattr(e, "cvec4_of") else e.construct(e.vec4, os_, os_, os_, os_)
    is_hidden = e.ueq(mode, e.cu(0))
    amax_word = G.amax_word_fn()
    mx = e.var(e.f32); e.set(mx, e.cf(0.0))       # this thread's max of the relu'd hidden values (before * inv_next), as the coder's epilogue keeps it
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
                bv = e.load(e.vec4, e.ac(e.ptr("StorageBuffer", e.vec4), Bias, e.ci(0), _off(e, G.Bias_base, e.shr(col, e.cu(2)))))
                v = e.fma(e.vec4, acc, osv, bv)
                oidx = e.shr(e.add(e.mul(orow, N), col), e.cu(2))
                t, f, m2 = e.if_else(is_hidden)
                vr = e.fmax(e.vec4, v, e.cvec4(0.0))
                m4 = e.fmax(e.f32, e.fmax(e.f32, e.extract(e.f32, vr, 0), e.extract(e.f32, vr, 1)), e.fmax(e.f32, e.extract(e.f32, vr, 2), e.extract(e.f32, vr, 3)))
                e.set(mx, e.fmax(e.f32, e.get(e.f32, mx), m4))
                v8 = e.fclamp(e.vec4, e.vts(vr, inv_next), e.cvec4(-448.0), e.cvec4(448.0))
                comps = [e.fconv(e.f8, e.extract(e.f32, v8, i)) for i in range(4)]
                e.store(e.ac(e.ptr("StorageBuffer", e.f8vec4), O8, e.ci(0), _off(e, G.O8_base, oidx)), e.construct(e.f8vec4, *comps)); e.branch(m2)
                e.start_block(f); e.store(e.ac(e.ptr("StorageBuffer", e.vec4), O32, e.ci(0), _off(e, G.O32_base, oidx)), v); e.branch(m2)
                e.start_block(m2)
            e.barrier_subgroup()
    # the hidden layer's amax: the subgroup max by explicit shuffles (max is order-free), lane 0 of each subgroup atomically maxes the float bits
    t, m2 = e.if_(is_hidden)
    a = e.get(e.f32, mx)
    for o in (16, 8, 4, 2, 1): a = e.fmax(e.f32, a, e.ins("OpGroupNonUniformShuffleXor", e.cu(3), a, e.cu(o), rt=e.f32))
    t0, m0 = e.if_(e.ueq(lane, e.cu(0)))
    e.ins("OpAtomicUMax", e.ac(e.ptr("StorageBuffer", e.u32), AM, e.ci(0), _off(e, G.AM_base, amax_word)), e.cu(1), e.cu(0), e.bitcast(e.u32, a), rt=e.u32)
    e.branch(m0); e.start_block(m0)
    e.branch(m2); e.start_block(m2)
    if ew_live_ is not None: e.branch(mep_); e.start_block(mep_)   # STEP 22j: the epilogue's merge

def main():
    out = os.path.join(HERE, "..", "build", "bin_ours"); dis = os.path.join(HERE, "..", "build", "dis_ours"); os.makedirs(out, exist_ok=True); os.makedirs(dis, exist_ok=True)
    for name, fn in (("coder_pack", build_pack), ("coder_gemm_fast4", build_gemm), ("coder_pack_s", lambda: build_pack(True)), ("coder_gemm_fast4s", lambda: build_gemm(True))):
        if EWC_GS and not name.startswith("coder_gemm"): continue   # STEP 22k: the cost form writes the two GEMM kernels alone, as <name>_ewc
        name = name + ("_ewc" if EWC_GS else "")
        m = fn(); p = os.path.join(out, name + ".spv"); n = m.write(p)
        disassemble(open(p, "rb").read(), os.path.join(dis, name + ".txt"))
        print(f"{name}: {n} words -> {p}; disassembly in build\\dis_ours\\{name}.txt")
    print("our SPIR-V emitted; gate it with vkrun (SHADERS=bin_ours)")

if __name__ == "__main__":
    main()
