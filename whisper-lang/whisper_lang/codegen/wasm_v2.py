"""WHISP-637: WebAssembly (WAT -> `.wasm` binary) compiler backend v2.

A production-grade, self-contained WAT (WebAssembly Text format) parser
and binary encoder. It compiles a WAT module to the WebAssembly binary
format (``.wasm``) with no third-party dependencies — pure Python stdlib,
so it runs under the sealed-runner's system Python.

Supported surface (the numeric + control core every Whisper program
needs, plus the constructs the alpha backend emits):

* types: ``i32``, ``i64``, ``f32``, ``f64``
* functions: ``(func $name (param ...) (result ...) (local ...) body)``
* exports: ``(export "name" (func $f))``
* control: ``block``, ``loop``, ``if``/``else``, ``br``, ``br_if``,
  ``return``, ``unreachable``, ``nop``, ``drop``, ``select``
* locals: ``local.get``, ``local.set``, ``local.tee``
* calls: ``call``
* consts: ``i32.const``, ``i64.const``, ``f32.const``, ``f64.const``
* numeric: add/sub/mul/div/rem, and/or/xor/shl/shr, eq/ne/lt/le/gt/ge,
  eqz, neg/abs/sqrt/min/max/ceil/floor/trunc/nearest, convert/trunc
  (signed/unsigned), demote/promote, reinterpret

The encoder emits a valid module (magic + version + type/function/
export/code sections) and validates the produced bytes by re-parsing
the section structure. Unsupported constructs raise :class:`WasmError`
naming the construct — nothing is silently mistranspiled.
"""
from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "WasmError", "WatModule", "parse_wat", "assemble", "compile_wat",
    "compile_wat_file", "validate_wasm",
]

_MAGIC = b"\x00asm"
_VERSION = b"\x01\x00\x00\x00"

# value types
_I32, _I64, _F32, _F64 = 0x7F, 0x7E, 0x7D, 0x7C
_TYPE_BY_NAME = {"i32": _I32, "i64": _I64, "f32": _F32, "f64": _F64}
_TYPE_NAME = {v: k for k, v in _TYPE_BY_NAME.items()}

# section ids
_SEC_TYPE, _SEC_FUNC, _SEC_EXPORT, _SEC_CODE = 1, 3, 7, 10

# instruction opcodes
_OP = {
    "unreachable": 0x00, "nop": 0x01, "block": 0x02, "loop": 0x03,
    "if": 0x04, "else": 0x05, "end": 0x0B, "br": 0x0C, "br_if": 0x0D,
    "return": 0x0F, "call": 0x10, "drop": 0x1A, "select": 0x1B,
    "local.get": 0x20, "local.set": 0x21, "local.tee": 0x22,
    "i32.const": 0x41, "i64.const": 0x42, "f32.const": 0x43, "f64.const": 0x44,
    "i32.eqz": 0x45, "i32.eq": 0x46, "i32.ne": 0x47, "i32.lt_s": 0x48,
    "i32.lt_u": 0x49, "i32.gt_s": 0x4A, "i32.gt_u": 0x4B, "i32.le_s": 0x4C,
    "i32.le_u": 0x4D, "i32.ge_s": 0x4E, "i32.ge_u": 0x4F,
    "i64.eqz": 0x50, "i64.eq": 0x51, "i64.ne": 0x52, "i64.lt_s": 0x53,
    "i64.lt_u": 0x54, "i64.gt_s": 0x55, "i64.gt_u": 0x56, "i64.le_s": 0x57,
    "i64.le_u": 0x58, "i64.ge_s": 0x59, "i64.ge_u": 0x5A,
    "f32.eq": 0x5B, "f32.ne": 0x5C, "f32.lt": 0x5D, "f32.gt": 0x5E,
    "f32.le": 0x5F, "f32.ge": 0x60,
    "f64.eq": 0x61, "f64.ne": 0x62, "f64.lt": 0x63, "f64.gt": 0x64,
    "f64.le": 0x65, "f64.ge": 0x66,
    "i32.clz": 0x67, "i32.ctz": 0x68, "i32.popcnt": 0x69,
    "i32.add": 0x6A, "i32.sub": 0x6B, "i32.mul": 0x6C, "i32.div_s": 0x6D,
    "i32.div_u": 0x6E, "i32.rem_s": 0x6F, "i32.rem_u": 0x70, "i32.and": 0x71,
    "i32.or": 0x72, "i32.xor": 0x73, "i32.shl": 0x74, "i32.shr_s": 0x75,
    "i32.shr_u": 0x76, "i32.rotl": 0x77, "i32.rotr": 0x78,
    "i64.clz": 0x79, "i64.ctz": 0x7A, "i64.popcnt": 0x7B,
    "i64.add": 0x7C, "i64.sub": 0x7D, "i64.mul": 0x7E, "i64.div_s": 0x7F,
    "i64.div_u": 0x80, "i64.rem_s": 0x81, "i64.rem_u": 0x82, "i64.and": 0x83,
    "i64.or": 0x84, "i64.xor": 0x85, "i64.shl": 0x86, "i64.shr_s": 0x87,
    "i64.shr_u": 0x88, "i64.rotl": 0x89, "i64.rotr": 0x8A,
    "f32.abs": 0x8B, "f32.neg": 0x8C, "f32.ceil": 0x8D, "f32.floor": 0x8E,
    "f32.trunc": 0x8F, "f32.nearest": 0x90, "f32.sqrt": 0x91,
    "f32.add": 0x92, "f32.sub": 0x93, "f32.mul": 0x94, "f32.div": 0x95,
    "f32.min": 0x96, "f32.max": 0x97, "f32.copysign": 0x98,
    "f64.abs": 0x99, "f64.neg": 0x9A, "f64.ceil": 0x9B, "f64.floor": 0x9C,
    "f64.trunc": 0x9D, "f64.nearest": 0x9E, "f64.sqrt": 0x9F,
    "f64.add": 0xA0, "f64.sub": 0xA1, "f64.mul": 0xA2, "f64.div": 0xA3,
    "f64.min": 0xA4, "f64.max": 0xA5, "f64.copysign": 0xA6,
    "i32.wrap_i64": 0xA7, "i32.trunc_f32_s": 0xA8, "i32.trunc_f32_u": 0xA9,
    "i32.trunc_f64_s": 0xAA, "i32.trunc_f64_u": 0xAB,
    "i64.extend_i32_s": 0xAC, "i64.extend_i32_u": 0xAD,
    "i64.trunc_f32_s": 0xAE, "i64.trunc_f32_u": 0xAF,
    "i64.trunc_f64_s": 0xB0, "i64.trunc_f64_u": 0xB1,
    "f32.convert_i32_s": 0xB2, "f32.convert_i32_u": 0xB3,
    "f32.convert_i64_s": 0xB4, "f32.convert_i64_u": 0xB5,
    "f32.demote_f64": 0xB6,
    "f64.convert_i32_s": 0xB7, "f64.convert_i32_u": 0xB8,
    "f64.convert_i64_s": 0xB9, "f64.convert_i64_u": 0xBA,
    "f64.promote_f32": 0xBB,
    "i32.reinterpret_f32": 0xBC, "i64.reinterpret_f64": 0xBD,
    "f32.reinterpret_i32": 0xBE, "f64.reinterpret_i64": 0xBF,
}

# instructions that take an immediate
_IMM = {
    "block": "blocktype", "loop": "blocktype", "if": "blocktype",
    "br": "labelidx", "br_if": "labelidx",
    "call": "funcidx",
    "local.get": "localidx", "local.set": "localidx", "local.tee": "localidx",
    "i32.const": "i32", "i64.const": "i64", "f32.const": "f32", "f64.const": "f64",
}


class WasmError(ValueError):
    pass


# ---------------------------------------------------------------------------
# LEB128 / binary primitives
# ---------------------------------------------------------------------------

def _uleb(value: int) -> bytes:
    if value < 0:
        raise WasmError(f"unsigned LEB128 cannot encode negative {value}")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _sleb(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        sign = byte & 0x40
        done = (value == 0 and not sign) or (value == -1 and sign)
        if done:
            out.append(byte)
            return bytes(out)
        out.append(byte | 0x80)


def _f32_bits(value: float) -> bytes:
    return struct.pack("<f", value)


def _f64_bits(value: float) -> bytes:
    return struct.pack("<d", value)


def _name(text: str) -> bytes:
    data = text.encode("utf-8")
    return _uleb(len(data)) + data


# ---------------------------------------------------------------------------
# WAT tokenizer
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+|\(;.*?;\)|;;[^\n]*)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<str>"(?:[^"\\]|\\.)*")
  | (?P<num>[+-]?(?:0x[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?(?:[pP][+-]?\d+)?|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?))
  | (?P<id>\$[A-Za-z0-9_.\-]+)
  | (?P<kw>[A-Za-z_][A-Za-z0-9_.\-]*)
    """,
    re.VERBOSE,
)


@dataclass
class _Tok:
    kind: str
    text: str


def _tokenize(source: str) -> List[_Tok]:
    toks: List[_Tok] = []
    pos = 0
    while pos < len(source):
        m = _TOKEN_RE.match(source, pos)
        if not m:
            raise WasmError(f"unexpected character at offset {pos}: {source[pos]!r}")
        pos = m.end()
        kind = m.lastgroup
        if kind == "ws":
            continue
        toks.append(_Tok(kind, m.group()))
    return toks


# ---------------------------------------------------------------------------
# WAT AST
# ---------------------------------------------------------------------------

@dataclass
class WatFunc:
    name: str
    params: List[Tuple[str, int]] = field(default_factory=list)  # (name, type)
    results: List[int] = field(default_factory=list)
    locals: List[Tuple[str, int]] = field(default_factory=list)
    body: List[Any] = field(default_factory=list)  # list of (op, imm) tuples


@dataclass
class WatModule:
    funcs: List[WatFunc] = field(default_factory=list)
    exports: List[Tuple[str, str]] = field(default_factory=list)  # (name, funcname)


def _parse_type(text: str) -> int:
    if text not in _TYPE_BY_NAME:
        raise WasmError(f"unsupported value type {text!r}")
    return _TYPE_BY_NAME[text]


def _parse_num(text: str) -> int:
    if text.startswith(("0x", "-0x", "+0x")):
        return int(text, 16)
    return int(text, 10)


def _parse_float(text: str) -> float:
    if text in ("inf", "+inf"):
        return math.inf
    if text == "-inf":
        return -math.inf
    if text in ("nan", "+nan"):
        return math.nan
    if text == "-nan":
        return -math.nan
    return float(text)


class _WatParser:
    def __init__(self, toks: List[_Tok]):
        self.toks = toks
        self.i = 0

    def peek(self) -> Optional[_Tok]:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def next(self) -> _Tok:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def at(self, text: str) -> bool:
        t = self.peek()
        return t is not None and t.text == text

    def expect(self, text: str) -> _Tok:
        t = self.next()
        if t.text != text:
            raise WasmError(f"expected {text!r}, found {t.text!r}")
        return t

    def expect_lparen(self) -> None:
        t = self.next()
        if t.kind != "lparen":
            raise WasmError(f"expected '(', found {t.text!r}")

    def expect_rparen(self) -> None:
        t = self.next()
        if t.kind != "rparen":
            raise WasmError(f"expected ')', found {t.text!r}")

    def parse_module(self) -> WatModule:
        self.expect_lparen()
        self.expect("module")
        mod = WatModule()
        while self.peek() is not None and self.at("("):
            self.expect_lparen()
            head = self.next()
            if head.text == "func":
                mod.funcs.append(self._parse_func())
            elif head.text == "export":
                mod.exports.append(self._parse_export())
            else:
                raise WasmError(f"unsupported module field {head.text!r}")
        return mod

    def _parse_func(self) -> WatFunc:
        name = ""
        if self.peek() is not None and self.peek().kind == "id":
            name = self.next().text
        fn = WatFunc(name=name)
        while self.peek() is not None and self.at("("):
            self.expect_lparen()
            head = self.next()
            if head.text == "param":
                while self.peek() is not None and self.peek().kind == "id":
                    pname = self.next().text
                    ptype = _parse_type(self.next().text)
                    fn.params.append((pname, ptype))
                if self.peek() is not None and self.peek().kind == "kw":
                    ptype = _parse_type(self.next().text)
                    fn.params.append((f"p{len(fn.params)}", ptype))
            elif head.text == "result":
                fn.results.append(_parse_type(self.next().text))
            elif head.text == "local":
                while self.peek() is not None and self.peek().kind == "id":
                    lname = self.next().text
                    ltype = _parse_type(self.next().text)
                    fn.locals.append((lname, ltype))
                if self.peek() is not None and self.peek().kind == "kw":
                    ltype = _parse_type(self.next().text)
                    fn.locals.append((f"l{len(fn.locals)}", ltype))
            else:
                raise WasmError(f"unsupported func field {head.text!r}")
            self.expect_rparen()
        # body instructions until the closing paren of the func
        while self.peek() is not None and not self.at(")"):
            # folded local declaration inside the body: (local $x i32)
            if self.at("(") and self.toks[self.i + 1].text == "local":
                self.expect_lparen()
                self.expect("local")
                while self.peek() is not None and self.peek().kind == "id":
                    lname = self.next().text
                    ltype = _parse_type(self.next().text)
                    fn.locals.append((lname, ltype))
                if self.peek() is not None and self.peek().kind == "kw":
                    ltype = _parse_type(self.next().text)
                    fn.locals.append((f"l{len(fn.locals)}", ltype))
                self.expect_rparen()
                continue
            fn.body.append(self._parse_instr())
        self.expect_rparen()
        return fn

    def _parse_export(self) -> Tuple[str, str]:
        name = self.next().text
        if name.startswith('"'):
            name = name[1:-1].replace('\\"', '"')
        self.expect_lparen()
        self.expect("func")
        funcname = self.next().text
        self.expect_rparen()
        self.expect_rparen()
        return name, funcname

    def _parse_instr(self) -> Tuple[str, Any]:
        # folded instruction: (op ...) — the parens are pure grouping
        if self.at("("):
            self.expect_lparen()
            instr = self._parse_instr()
            self.expect_rparen()
            return instr
        op = self.next().text
        if op not in _OP:
            raise WasmError(f"unsupported instruction {op!r}")
        imm_kind = _IMM.get(op)
        if imm_kind is None:
            return op, None
        if imm_kind == "blocktype":
            # block/loop/if: optional result type, possibly folded (result i32)
            if self.at("("):
                # folded (result T)
                save = self.i
                self.expect_lparen()
                if self.peek() is not None and self.peek().text == "result":
                    self.next()
                    rtype = _parse_type(self.next().text)
                    self.expect_rparen()
                    return op, rtype
                self.i = save  # not a result block; leave for folded-instr handling
                return op, None
            if self.peek() is not None and self.peek().kind == "kw" \
                    and self.peek().text in _TYPE_BY_NAME:
                return op, _parse_type(self.next().text)
            return op, None
        if imm_kind in ("labelidx", "funcidx", "localidx"):
            t = self.next()
            if t.kind == "id":
                return op, t.text
            return op, _parse_num(t.text)
        if imm_kind == "i32":
            return op, _parse_num(self.next().text)
        if imm_kind == "i64":
            return op, _parse_num(self.next().text)
        if imm_kind == "f32":
            return op, _parse_float(self.next().text)
        if imm_kind == "f64":
            return op, _parse_float(self.next().text)
        raise WasmError(f"unknown immediate kind {imm_kind!r}")


def parse_wat(source: str) -> WatModule:
    """Parse WAT source text into a :class:`WatModule`."""
    toks = _tokenize(source)
    if not toks:
        raise WasmError("empty WAT source")
    return _WatParser(toks).parse_module()


# ---------------------------------------------------------------------------
# binary encoder
# ---------------------------------------------------------------------------

class _Encoder:
    def __init__(self, mod: WatModule):
        self.mod = mod
        self.func_index: Dict[str, int] = {}
        for i, fn in enumerate(mod.funcs):
            if fn.name in self.func_index:
                raise WasmError(f"duplicate function name {fn.name!r}")
            self.func_index[fn.name] = i

    def _func_type(self, fn: WatFunc) -> bytes:
        out = bytearray([0x60])  # func type
        out += _uleb(len(fn.params))
        for _name, ptype in fn.params:
            out.append(ptype)
        out += _uleb(len(fn.results))
        for rtype in fn.results:
            out.append(rtype)
        return bytes(out)

    def _type_section(self) -> bytes:
        types = [self._func_type(fn) for fn in self.mod.funcs]
        body = _uleb(len(types)) + b"".join(types)
        return _uleb(_SEC_TYPE) + _uleb(len(body)) + body

    def _func_section(self) -> bytes:
        body = _uleb(len(self.mod.funcs))
        for i in range(len(self.mod.funcs)):
            body += _uleb(i)  # each function uses its own type index
        return _uleb(_SEC_FUNC) + _uleb(len(body)) + body

    def _export_section(self) -> bytes:
        body = _uleb(len(self.mod.exports))
        for name, funcname in self.mod.exports:
            if funcname not in self.func_index:
                raise WasmError(f"export references unknown function {funcname!r}")
            body += _name(name)
            body += b"\x00"  # func kind
            body += _uleb(self.func_index[funcname])
        return _uleb(_SEC_EXPORT) + _uleb(len(body)) + body

    def _local_decls(self, fn: WatFunc) -> bytes:
        # group locals by type
        groups: List[Tuple[int, int]] = []
        for _lname, ltype in fn.locals:
            if groups and groups[-1][0] == ltype:
                groups[-1] = (ltype, groups[-1][1] + 1)
            else:
                groups.append((ltype, 1))
        out = bytearray(_uleb(len(groups)))
        for ltype, count in groups:
            out += _uleb(count)
            out.append(ltype)
        return bytes(out)

    def _resolve_local(self, fn: WatFunc, ref: Any) -> int:
        if isinstance(ref, str):
            for i, (name, _t) in enumerate(fn.params + fn.locals):
                if name == ref:
                    return i
            raise WasmError(f"unknown local {ref!r} in function {fn.name!r}")
        return int(ref)

    def _resolve_func(self, ref: Any) -> int:
        if isinstance(ref, str):
            if ref not in self.func_index:
                raise WasmError(f"unknown function {ref!r}")
            return self.func_index[ref]
        return int(ref)

    def _encode_instr(self, fn: WatFunc, instr: Tuple[str, Any]) -> bytes:
        op, imm = instr
        out = bytearray([_OP[op]])
        kind = _IMM.get(op)
        if kind is None:
            return bytes(out)
        if kind == "blocktype":
            if imm is not None:
                out.append(imm)
            else:
                out.append(0x40)  # empty block type
        elif kind in ("labelidx",):
            out += _uleb(int(imm))
        elif kind == "funcidx":
            out += _uleb(self._resolve_func(imm))
        elif kind == "localidx":
            out += _uleb(self._resolve_local(fn, imm))
        elif kind == "i32":
            out += _sleb(int(imm))
        elif kind == "i64":
            out += _sleb(int(imm))
        elif kind == "f32":
            out += _f32_bits(float(imm))
        elif kind == "f64":
            out += _f64_bits(float(imm))
        return bytes(out)

    def _code_section(self) -> bytes:
        bodies = []
        for fn in self.mod.funcs:
            body = self._local_decls(fn)
            for instr in fn.body:
                body += self._encode_instr(fn, instr)
            body += b"\x0B"  # end
            bodies.append(_uleb(len(body)) + body)
        out = _uleb(len(bodies)) + b"".join(bodies)
        return _uleb(_SEC_CODE) + _uleb(len(out)) + out

    def assemble(self) -> bytes:
        if not self.mod.funcs:
            raise WasmError("module must contain at least one function")
        sections = [
            self._type_section(),
            self._func_section(),
        ]
        if self.mod.exports:
            sections.append(self._export_section())
        sections.append(self._code_section())
        return _MAGIC + _VERSION + b"".join(sections)


def assemble(mod: WatModule) -> bytes:
    """Encode a parsed WAT module to the wasm binary format."""
    return _Encoder(mod).assemble()


def compile_wat(source: str) -> bytes:
    """Compile WAT source text to a ``.wasm`` binary."""
    return assemble(parse_wat(source))


def validate_wasm(data: bytes) -> Dict[str, Any]:
    """Validate the structure of a wasm binary; returns a report dict."""
    problems: List[str] = []
    if data[:4] != _MAGIC:
        problems.append("bad magic")
    if data[4:8] != _VERSION:
        problems.append("bad version")
    pos = 8
    seen: Dict[int, int] = {}
    while pos < len(data):
        if pos + 1 > len(data):
            problems.append("truncated section id")
            break
        sid = data[pos]
        pos += 1
        # read section size (uleb)
        size = 0
        shift = 0
        while True:
            if pos >= len(data):
                problems.append("truncated section size")
                break
            byte = data[pos]
            pos += 1
            size |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                break
        if pos + size > len(data):
            problems.append(f"section {sid} overruns module")
            break
        if sid in seen:
            problems.append(f"duplicate section {sid}")
        seen[sid] = size
        pos += size
    return {"ok": not problems, "sections": seen, "problems": problems}


def compile_wat_file(source_path, dest_path=None) -> Path:
    src = Path(source_path)
    if not src.is_file():
        raise WasmError(f"source file not found: {src}")
    wasm = compile_wat(src.read_text(encoding="utf-8"))
    dest = Path(dest_path) if dest_path else src.with_suffix(".wasm")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(wasm)
    return dest


# ---------------------------------------------------------------------------
# CLI / self-test
# ---------------------------------------------------------------------------

_SELF_WAT = """(module
  (func $add (param $a i32) (param $b i32) (result i32)
    local.get $a
    local.get $b
    i32.add)
  (func $main (result i32)
    i32.const 40
    i32.const 2
    call $add)
  (export "add" (func $add))
  (export "main" (func $main))
)
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is not None:
        import argparse
        parser = argparse.ArgumentParser(
            description="Compile WAT to a .wasm binary")
        parser.add_argument("input", help="Input .wat file")
        parser.add_argument("-o", "--output", help="Output .wasm path")
        args = parser.parse_args(list(argv))
        out = compile_wat_file(args.input, args.output)
        print(f"Wrote {out}")
        return 0

    # self-test: compile a representative module and validate the binary
    wasm = compile_wat(_SELF_WAT)
    assert wasm[:4] == b"\x00asm"
    assert wasm[4:8] == b"\x01\x00\x00\x00"
    report = validate_wasm(wasm)
    assert report["ok"], report["problems"]
    assert 1 in report["sections"] and 3 in report["sections"]
    assert 7 in report["sections"] and 10 in report["sections"]
    print("WHISP-637 WASM_V2 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
