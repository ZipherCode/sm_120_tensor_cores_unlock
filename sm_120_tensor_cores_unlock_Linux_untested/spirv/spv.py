#!/usr/bin/env python3
r"""
spv.py -- a SPIR-V disassembler and module builder, both driven by the published SPIR-V grammar
(third_party\SPIRV-Headers\include\spirv\unified1\spirv.core.grammar.json, Khronos).  No opcode
or enumerant is typed in by hand: names, opcodes, operand kinds and enum values all come from the grammar.

    python spv.py dis <file.spv>            disassemble to text (our reading of any module, e.g. glslang's output)
    python spv.py ops <regex>               list instructions / enumerants matching a pattern

Builder use (see gen_spirv.py):
    m = Module()
    t_u32 = m.type("OpTypeInt", 32, 0)
    ...                                     (types, constants, instructions; see class E in gen_spirv.py)
    m.write("out.spv")
"""
import os, sys, json, re, struct
HERE = os.path.dirname(os.path.abspath(__file__))
GRAMMAR = os.path.join(HERE, "..", "third_party", "SPIRV-Headers", "include", "spirv", "unified1", "spirv.core.grammar.json")
MAGIC = 0x07230203

class Grammar:
    def __init__(self, path=GRAMMAR):
        g = json.load(open(path, encoding="utf-8"))
        self.version = (g["major_version"], g["minor_version"])
        self.by_name = {i["opname"]: i for i in g["instructions"]}
        self.by_code = {}
        for i in g["instructions"]: self.by_code.setdefault(i["opcode"], i)     # aliases share an opcode: keep the first
        self.kinds = {k["kind"]: k for k in g["operand_kinds"]}
        self.enum_by_value = {}
        for k in g["operand_kinds"]:
            if k["category"] in ("ValueEnum", "BitEnum"):
                d = {}
                for e in k["enumerants"]:
                    v = e["value"]; v = int(v, 0) if isinstance(v, str) else v
                    d.setdefault(v, e)                                          # first name wins (aliases)
                self.enum_by_value[k["kind"]] = d
    def enum(self, kind, name):
        for e in self.kinds[kind]["enumerants"]:
            if e["enumerant"] == name: v = e["value"]; return int(v, 0) if isinstance(v, str) else v
        raise KeyError(f"{kind}.{name}")
    def opcode(self, opname): return self.by_name[opname]["opcode"]

G = Grammar()

# ------------------------------------------------------------------ disassembler
def _str_from_words(words, i):
    bs = bytearray()
    while True:
        w = words[i]; i += 1
        for b in w.to_bytes(4, "little"):
            if b == 0: return bs.decode("utf-8", "replace"), i
            bs.append(b)

def disassemble(data, out=None):
    words = struct.unpack("<%dI" % (len(data) // 4), data)
    assert words[0] == MAGIC, "not a SPIR-V module"
    ver = words[1]; bound = words[3]
    lines = [f"; SPIR-V {ver >> 16 & 0xFF}.{ver >> 8 & 0xFF}, generator 0x{words[2]:08x}, bound {bound}"]
    types = {}          # id -> ("int"/"float", width) for context-dependent literals
    names = {}
    i = 5
    while i < len(words):
        w = words[i]; n = w >> 16; op = w & 0xFFFF
        ins = G.by_code.get(op); ops = words[i + 1:i + n]
        if ins is None: lines.append(f"  ; unknown opcode {op} ({n} words)"); i += n; continue
        text, res_type, res = [], None, None
        j = 0
        for od in ins.get("operands", []):
            kind, q = od["kind"], od.get("quantifier", "")
            def one():
                nonlocal j, res, res_type
                if j >= len(ops): return None
                if kind == "IdResultType": res_type = ops[j]; j += 1; return None
                if kind == "IdResult": res = ops[j]; j += 1; return None
                if kind in ("IdRef", "IdScope", "IdMemorySemantics"): v = ops[j]; j += 1; return f"%{v}" + (f"({names[v]})" if v in names else "")
                if kind == "LiteralString": s, j2 = _str_from_words(ops, j); j = j2; return json.dumps(s)
                if kind == "LiteralInteger" or kind == "LiteralExtInstInteger": v = ops[j]; j += 1; return str(v)
                if kind == "LiteralContextDependentNumber":
                    t = types.get(res_type);
                    if t and t[1] == 64: v = ops[j] | (ops[j + 1] << 32); j += 2
                    else: v = ops[j]; j += 1
                    if t and t[0] == "float": return repr(struct.unpack("<f", struct.pack("<I", v))[0]) if t[1] == 32 else f"0x{v:x}"
                    return str(v)
                if kind in ("PairLiteralIntegerIdRef",): a, b = ops[j], ops[j + 1]; j += 2; return f"{a}:%{b}"
                if kind in ("PairIdRefLiteralInteger",): a, b = ops[j], ops[j + 1]; j += 2; return f"%{a}:{b}"
                if kind in ("PairIdRefIdRef",): a, b = ops[j], ops[j + 1]; j += 2; return f"%{a} %{b}"
                k = G.kinds.get(kind)
                if k and k["category"] == "ValueEnum":
                    v = ops[j]; j += 1; e = G.enum_by_value[kind].get(v); s = e["enumerant"] if e else str(v)
                    for p in (e.get("parameters", []) if e else []): s += " " + str(ops[j]); j += 1          # enum parameters: literals/ids as raw
                    return s
                if k and k["category"] == "BitEnum":
                    v = ops[j]; j += 1; parts = []
                    if v == 0: parts.append(G.enum_by_value[kind].get(0, {"enumerant": "None"})["enumerant"])
                    for bit, e in G.enum_by_value[kind].items():
                        if bit and (v & bit):
                            s = e["enumerant"]
                            for p in e.get("parameters", []): s += f"({ops[j]})"; j += 1
                            parts.append(s)
                    return "|".join(parts)
                v = ops[j]; j += 1; return f"?{kind}:{v}"
            if q == "*":
                while j < len(ops):
                    s = one();
                    if s is not None: text.append(s)
            elif q == "?":
                if j < len(ops):
                    s = one();
                    if s is not None: text.append(s)
            else:
                s = one()
                if s is not None: text.append(s)
        if ins["opname"] == "OpTypeInt": types[res] = ("int", ops[1])
        if ins["opname"] == "OpTypeFloat": types[res] = ("float", ops[1])
        if ins["opname"] == "OpName": names[ops[0]] = _str_from_words(ops, 1)[0]
        head = (f"%{res} = " if res is not None else "") + ins["opname"] + (f" %{res_type}" if res_type is not None else "")
        lines.append(("  " + head + " " + " ".join(text)).rstrip())
        i += n
    s = "\n".join(lines) + "\n"
    if out: open(out, "w", encoding="utf-8").write(s)
    return s

# ------------------------------------------------------------------ builder
class Module:
    """emits a SPIR-V module in the logical layout; operands are python ints (ids/literals), floats, strings"""
    def __init__(self, version=(1, 6)):
        self.version = version; self.next_id = 1
        self.caps, self.exts, self.imports, self.memmodel, self.entries, self.modes, self.debug, self.decos, self.types, self.funcs = [], [], [], [], [], [], [], [], [], []
        self.type_cache = {}
    def id(self): v = self.next_id; self.next_id += 1; return v
    @staticmethod
    def _words(opname, operands):
        ws = []
        for o in operands:
            if isinstance(o, bool): ws.append(1 if o else 0)
            elif isinstance(o, int): ws.append(o & 0xFFFFFFFF)
            elif isinstance(o, float): ws.append(struct.unpack("<I", struct.pack("<f", o))[0])
            elif isinstance(o, str):
                bs = o.encode("utf-8") + b"\0"; bs += b"\0" * ((4 - len(bs) % 4) % 4)
                ws += list(struct.unpack("<%dI" % (len(bs) // 4), bs))
            elif isinstance(o, (list, tuple)): ws += Module._words(opname, o)
            else: raise TypeError(f"{opname}: operand {o!r}")
        return ws
    def ins(self, section, opname, *operands, result=False, result_type=None):
        """append an instruction; returns the result id when result=True"""
        rid = self.id() if result else None
        ops = ([result_type] if result_type is not None else []) + ([rid] if rid is not None else []) + list(operands)
        ws = self._words(opname, ops)
        section.append(((len(ws) + 1) << 16) | G.opcode(opname)); section.extend(ws)
        return rid
    def cap(self, name): self.ins(self.caps, "OpCapability", G.enum("Capability", name))
    def ext(self, name): self.ins(self.exts, "OpExtension", name)
    def type(self, opname, *operands):
        key = (opname,) + tuple(operands)
        if key in self.type_cache: return self.type_cache[key]
        rid = self.ins(self.types, opname, *operands, result=True); self.type_cache[key] = rid; return rid
    def const(self, type_id, *literal_words):
        key = ("OpConstant", type_id) + tuple(literal_words)
        if key in self.type_cache: return self.type_cache[key]
        rid = self.ins(self.types, "OpConstant", *literal_words, result=True, result_type=type_id); self.type_cache[key] = rid; return rid
    def decorate(self, target, name, *params): self.ins(self.decos, "OpDecorate", target, G.enum("Decoration", name), *params)
    def member_decorate(self, target, member, name, *params): self.ins(self.decos, "OpMemberDecorate", target, member, G.enum("Decoration", name), *params)
    def name(self, target, s): self.ins(self.debug, "OpName", target, s)
    def write(self, path, generator=0x00C0DE01):
        body = self.caps + self.exts + self.imports + self.memmodel + self.entries + self.modes + self.debug + self.decos + self.types + self.funcs
        hdr = [MAGIC, (self.version[0] << 16) | (self.version[1] << 8), generator, self.next_id, 0]
        open(path, "wb").write(struct.pack("<%dI" % (len(hdr) + len(body)), *(hdr + body)))
        return len(hdr) + len(body)

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "dis":
        out = sys.argv[3] if len(sys.argv) > 3 else None
        s = disassemble(open(sys.argv[2], "rb").read(), out); print(s if not out else f"wrote {out} ({s.count(chr(10))} lines)")
    elif len(sys.argv) >= 3 and sys.argv[1] == "ops":
        rx = re.compile(sys.argv[2])
        for n, i in G.by_name.items():
            if rx.search(n): print(f"{n} = {i['opcode']}: " + " ".join(o['kind'] + o.get('quantifier', '') for o in i.get('operands', [])))
        for kind, k in G.kinds.items():
            if k["category"] in ("ValueEnum", "BitEnum"):
                for e in k["enumerants"]:
                    if rx.search(e["enumerant"]): print(f"{kind}.{e['enumerant']} = {e['value']}")
    else:
        print(__doc__)
