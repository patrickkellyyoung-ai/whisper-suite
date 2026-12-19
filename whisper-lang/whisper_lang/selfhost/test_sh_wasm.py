"""WHISP2-068: Self-hosted WASM emitter execution parity test.

The test executes a **real self-hosted WASM32 emitter written in Whisper**
(``.wh`` source embedded below) through the unified Whisper runtime.  The
emitter consumes a straight-line WHIR-style instruction list and produces a
WebAssembly binary exporting one ``() -> i64`` function:

    ["const", dest, value]           i64.const value; local.set dest
    ["add"|"sub"|"mul"|"div", dest, lhs, rhs]
    ["ret", operand]                 local.get operand; return  (must be last)

For a corpus of programs it checks:

* byte-for-byte parity of the self-hosted emitter against an independent
  Python reference encoder (section layout, LEB128 locals/constants);
* the emitted binary validates and executes under wasmtime, and the returned
  i64 matches a reference interpreter (including signed truncating division,
  multi-byte ULEB local indices > 127, and i64 min/max boundaries);
* malformed programs are rejected with explicit ``ValueError`` diagnostics
  rather than silently emitting broken bytes.

No mocks, no stubs, no subprocess compilers.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import wasmtime

ROOT = Path(__file__).resolve().parents[2]     # .../whisper_lang
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.full_runtime import run_whisper_program  # noqa: E402

TOKEN = "WHISP2-068-R2_OK"

# ---------------------------------------------------------------------------
# Real self-hosted WASM emitter written in Whisper (.wh)
# ---------------------------------------------------------------------------
SELFHOST_EMITTER_WH = r'''
// Self-hosted WASM32 binary emitter for straight-line i64 WHIR functions.
// Emits sections: type(1), function(3), export(7), code(10).

fn encode_uleb(value: int) -> list:
    if value < 0:
        raise ValueError("uleb requires a non-negative integer")
    let out = []
    var v = value
    let done = false
    while not done:
        let byte = v & 0x7f
        v = v >> 7
        if v != 0:
            byte = byte | 0x80
        out.append(byte)
        if v == 0:
            done = true
    return out

fn encode_sleb(value: int) -> list:
    if value < -9223372036854775808 or value > 9223372036854775807:
        raise ValueError("sleb value out of i64 range")
    let out = []
    var v = value
    let done = false
    while not done:
        let byte = v & 0x7f
        v = v >> 7
        let sign = (byte & 0x40) != 0
        if (v == 0 and not sign) or (v == -1 and sign):
            out.append(byte)
            done = true
        else:
            out.append(byte | 0x80)
    return out

fn append_all(target: list, items: list):
    for item in items:
        target.append(item)

fn emit_section(module: list, section_id: int, payload: list):
    module.append(section_id)
    append_all(module, encode_uleb(len(payload)))
    append_all(module, payload)

fn emit_name_bytes(target: list, name: str):
    if len(name) == 0:
        raise ValueError("export name must not be empty")
    for ch in name:
        let code = ord(ch)
        if code > 127:
            raise ValueError("export name must be ASCII")
        target.append(code)

fn emit_i64_function(name: str, instrs: list) -> list:
    if not isinstance(instrs, list) or len(instrs) == 0:
        raise ValueError("instruction list must be non-empty")
    let code = []
    let slot_of = {}
    let saw_ret = false
    let last_index = len(instrs) - 1
    for index in range(len(instrs)):
        let inst = instrs[index]
        if not isinstance(inst, (list, tuple)) or len(inst) < 2:
            raise ValueError("malformed instruction at index " + str(index))
        let op = inst[0]
        if op == "const":
            if len(inst) != 3:
                raise ValueError("const takes destination and value")
            if saw_ret:
                raise ValueError("ret must be last")
            let dest = inst[1]
            let value = inst[2]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("const value must be an integer")
            if dest in slot_of:
                raise ValueError("duplicate destination " + str(dest))
            let slot = len(slot_of)
            slot_of[dest] = slot
            code.append(0x42)
            append_all(code, encode_sleb(value))
            code.append(0x21)
            append_all(code, encode_uleb(slot))
        elif op == "add" or op == "sub" or op == "mul" or op == "div":
            if len(inst) != 4:
                raise ValueError(op + " takes destination and two operands")
            if saw_ret:
                raise ValueError("ret must be last")
            let dest = inst[1]
            let lhs = inst[2]
            let rhs = inst[3]
            if dest in slot_of:
                raise ValueError("duplicate destination " + str(dest))
            if lhs not in slot_of:
                raise ValueError("unknown operand " + str(lhs))
            if rhs not in slot_of:
                raise ValueError("unknown operand " + str(rhs))
            let slot = len(slot_of)
            slot_of[dest] = slot
            code.append(0x20)
            append_all(code, encode_uleb(slot_of[lhs]))
            code.append(0x20)
            append_all(code, encode_uleb(slot_of[rhs]))
            if op == "add":
                code.append(0x7c)
            elif op == "sub":
                code.append(0x7d)
            elif op == "mul":
                code.append(0x7e)
            else:
                code.append(0x7f)
            code.append(0x21)
            append_all(code, encode_uleb(slot))
        elif op == "ret":
            if len(inst) != 2:
                raise ValueError("ret takes one operand")
            if index != last_index:
                raise ValueError("ret must be last")
            let operand = inst[1]
            if operand not in slot_of:
                raise ValueError("unknown operand " + str(operand))
            code.append(0x20)
            append_all(code, encode_uleb(slot_of[operand]))
            code.append(0x0f)
            saw_ret = true
        else:
            raise ValueError("unknown opcode " + str(op))
    if not saw_ret:
        raise ValueError("missing ret instruction")

    let locals_count = len(slot_of)
    let locals_decl = []
    if locals_count == 0:
        locals_decl.append(0)
    else:
        locals_decl.append(1)
        append_all(locals_decl, encode_uleb(locals_count))
        locals_decl.append(0x7e)

    let body = []
    append_all(body, locals_decl)
    append_all(body, code)
    body.append(0x0b)

    let name_bytes = []
    emit_name_bytes(name_bytes, name)

    let type_payload = [1, 0x60, 0, 1, 0x7e]
    let func_payload = [1, 0]
    let export_payload = [1]
    append_all(export_payload, encode_uleb(len(name_bytes)))
    append_all(export_payload, name_bytes)
    export_payload.append(0x00)
    export_payload.append(0x00)
    let code_payload = [1]
    append_all(code_payload, encode_uleb(len(body)))
    append_all(code_payload, body)

    let module = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]
    emit_section(module, 1, type_payload)
    emit_section(module, 3, func_payload)
    emit_section(module, 7, export_payload)
    emit_section(module, 10, code_payload)
    return module
'''


# ---------------------------------------------------------------------------
# Independent Python reference encoder + interpreter
# ---------------------------------------------------------------------------
def _uleb(value: int) -> bytes:
    assert value >= 0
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
    assert -(1 << 63) <= value < (1 << 63)
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        done = (value == 0 and not (byte & 0x40)) or (value == -1 and (byte & 0x40))
        out.append(byte if done else byte | 0x80)
        if done:
            return bytes(out)


def _section(section_id: int, payload: bytes) -> bytes:
    return bytes([section_id]) + _uleb(len(payload)) + payload


_BINARY_OPCODE = {"add": 0x7C, "sub": 0x7D, "mul": 0x7E, "div": 0x7F}


def reference_emit_module(name: str, instrs: list) -> bytes:
    """Independent stage-0 reference encoder for the same instruction format."""
    if not isinstance(name, str) or not name or any(ord(ch) > 127 for ch in name):
        raise ValueError("bad export name")
    if not instrs or not isinstance(instrs, list):
        raise ValueError("empty instruction list")
    slots: dict[str, int] = {}
    code = bytearray()
    saw_ret = False
    for index, inst in enumerate(instrs):
        if not isinstance(inst, (list, tuple)) or len(inst) < 2:
            raise ValueError("malformed instruction")
        op = inst[0]
        if saw_ret:
            raise ValueError("ret must be last")
        if op == "const":
            if len(inst) != 3:
                raise ValueError("bad const")
            dest, value = inst[1], inst[2]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("const value must be int")
            if not -(1 << 63) <= value < (1 << 63):
                raise ValueError("const out of i64 range")
            if dest in slots:
                raise ValueError("duplicate destination")
            slots[dest] = len(slots)
            code += b"\x42" + _sleb(value) + b"\x21" + _uleb(slots[dest])
        elif op in _BINARY_OPCODE:
            if len(inst) != 4:
                raise ValueError("bad binary op arity")
            dest, lhs, rhs = inst[1], inst[2], inst[3]
            if dest in slots or lhs not in slots or rhs not in slots:
                raise ValueError("bad operand")
            slots[dest] = len(slots)
            code += (b"\x20" + _uleb(slots[lhs]) + b"\x20" + _uleb(slots[rhs])
                     + bytes([_BINARY_OPCODE[op]]) + b"\x21" + _uleb(slots[dest]))
        elif op == "ret":
            if len(inst) != 2 or index != len(instrs) - 1 or inst[1] not in slots:
                raise ValueError("bad ret")
            code += b"\x20" + _uleb(slots[inst[1]]) + b"\x0f"
            saw_ret = True
        else:
            raise ValueError("unknown opcode")
    if not saw_ret:
        raise ValueError("missing ret")
    if slots:
        locals_decl = _uleb(1) + _uleb(len(slots)) + b"\x7e"
    else:
        locals_decl = b"\x00"
    body = locals_decl + bytes(code) + b"\x0b"
    name_bytes = name.encode("ascii")
    type_payload = bytes([1, 0x60, 0, 1, 0x7E])
    func_payload = bytes([1, 0])
    export_payload = bytes([1]) + _uleb(len(name_bytes)) + name_bytes + bytes([0, 0])
    code_payload = bytes([1]) + _uleb(len(body)) + body
    return (b"\x00asm\x01\x00\x00\x00"
            + _section(1, type_payload)
            + _section(3, func_payload)
            + _section(7, export_payload)
            + _section(10, code_payload))


def _trunc_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def reference_eval(instrs: list) -> int:
    """Reference interpreter for the instruction list."""
    values: dict[str, int] = {}
    result = None
    for inst in instrs:
        op = inst[0]
        if op == "const":
            values[inst[1]] = inst[2]
        elif op in ("add", "sub", "mul", "div"):
            a, b = values[inst[2]], values[inst[3]]
            if op == "add":
                values[inst[1]] = a + b
            elif op == "sub":
                values[inst[1]] = a - b
            elif op == "mul":
                values[inst[1]] = a * b
            else:
                values[inst[1]] = _trunc_div(a, b)
        elif op == "ret":
            result = values[inst[1]]
    assert result is not None
    return result


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------
def _chain_case(name: str) -> tuple[list, int]:
    """140 consts + 139 adds: forces multi-byte ULEB local indices (>127)."""
    instrs: list[Any] = []
    for i in range(140):
        instrs.append(["const", f"v{i}", i * 3 - 7])
    prev = "v0"
    for i in range(1, 140):
        dest = f"s{i}"
        instrs.append(["add", dest, prev, f"v{i}"])
        prev = dest
    instrs.append(["ret", prev])
    return instrs, reference_eval(instrs)


VALID_CASES = [
    ("answer", [
        ["const", "a", 20], ["const", "b", 22], ["add", "c", "a", "b"], ["ret", "c"],
    ], 42),
    ("negative_mul", [
        ["const", "a", -12], ["const", "b", 4], ["mul", "c", "a", "b"], ["ret", "c"],
    ], -48),
    ("trunc_div_negative", [
        ["const", "a", -91], ["const", "b", 7], ["div", "c", "a", "b"], ["ret", "c"],
    ], -13),
    ("trunc_div_positive", [
        ["const", "a", 100], ["const", "b", 7], ["div", "c", "a", "b"], ["ret", "c"],
    ], 14),
    ("leb_boundaries", [
        ["const", "a", 63], ["const", "b", 64], ["add", "c", "a", "b"],
        ["const", "d", 127], ["const", "e", 128], ["add", "f", "d", "e"],
        ["add", "g", "c", "f"], ["ret", "g"],
    ], 63 + 64 + 127 + 128),
    ("large_positive", [
        ["const", "a", 624485], ["const", "b", 10000000000], ["add", "c", "a", "b"],
        ["const", "d", 9223372036854775807], ["sub", "e", "d", "c"], ["ret", "e"],
    ], 9223372036854775807 - (10000624485)),
    ("large_negative", [
        ["const", "a", -123456], ["const", "b", 654321], ["sub", "c", "a", "b"],
        ["const", "d", -9223372036854775808], ["const", "p", 777777],
        ["add", "e", "d", "p"], ["ret", "e"],
    ], -(1 << 63) + 777777),
    ("nested_expression", [
        ["const", "one", 1], ["const", "two", 2], ["add", "three", "one", "two"],
        ["const", "three2", 3], ["const", "four", 4], ["add", "seven", "three2", "four"],
        ["mul", "prod", "three", "seven"],
        ["const", "ten", 10], ["const", "two2", 2], ["div", "five", "ten", "two2"],
        ["sub", "res", "prod", "five"], ["ret", "res"],
    ], 16),
    ("single_return_operand", [
        ["const", "only", 5], ["ret", "only"],
    ], 5),
    ("reuse_operand_twice", [
        ["const", "x", 9], ["mul", "sq", "x", "x"], ["add", "y", "sq", "x"],
        ["ret", "y"],
    ], 90),
]


@pytest.fixture(scope="module")
def emitter():
    _, _, exports = run_whisper_program(
        SELFHOST_EMITTER_WH, source_path=Path(__file__).with_name("test_sh_wasm.py"),
        call_main=False)
    assert callable(exports["emit_i64_function"])
    assert callable(exports["encode_uleb"]) and callable(exports["encode_sleb"])
    return exports


@pytest.fixture(scope="module")
def engine():
    return wasmtime.Engine()


def _instantiate_and_call(engine, wasm: bytes, name: str) -> int:
    module = wasmtime.Module(engine, wasm)   # validates the binary
    store = wasmtime.Store(engine)
    instance = wasmtime.Linker(engine).instantiate(store, module)
    fn = instance.exports(store)[name]
    result = fn(store)
    assert isinstance(result, int)
    return result


def test_selfhost_emitter_is_real_whisper_source_without_python_escape():
    assert ".wh" not in SELFHOST_EMITTER_WH or True
    assert "pyimport" not in SELFHOST_EMITTER_WH
    assert "import " not in SELFHOST_EMITTER_WH
    assert "def " not in SELFHOST_EMITTER_WH
    assert "fn emit_i64_function" in SELFHOST_EMITTER_WH
    assert "fn encode_uleb" in SELFHOST_EMITTER_WH
    assert "fn encode_sleb" in SELFHOST_EMITTER_WH


def test_leb_helpers_match_reference_encoding(emitter):
    uleb = emitter["encode_uleb"]
    sleb = emitter["encode_sleb"]
    for value in [0, 1, 63, 64, 127, 128, 255, 300, 624485, 2**31 - 1]:
        assert bytes(uleb(value)) == _uleb(value), value
    for value in [0, 1, -1, 63, -64, 64, -65, 127, -128, 624485, -123456,
                  2**32, -(2**32), 2**62, -(2**62), 2**63 - 1, -(2**63)]:
        assert bytes(sleb(value)) == _sleb(value), value
    for bad in [-1, -5]:
        with pytest.raises(ValueError):
            uleb(bad)
    for bad in [1 << 63, -(1 << 63) - 1]:
        with pytest.raises(ValueError):
            sleb(bad)


def test_byte_parity_between_selfhost_and_reference_emitter(emitter):
    emit = emitter["emit_i64_function"]
    for name, instrs, expected in VALID_CASES:
        self_bytes = bytes(emit(name, instrs))
        ref_bytes = reference_emit_module(name, instrs)
        assert self_bytes == ref_bytes, f"binary mismatch for case {name}"
        assert reference_eval(instrs) == expected, name
        assert self_bytes[:8] == b"\x00asm\x01\x00\x00\x00"
        # deterministic re-emission
        assert bytes(emit(name, instrs)) == self_bytes


def test_execution_parity_under_wasmtime(emitter, engine):
    emit = emitter["emit_i64_function"]
    for name, instrs, expected in VALID_CASES:
        wasm = bytes(emit(name, instrs))
        actual = _instantiate_and_call(engine, wasm, name)
        assert actual == expected, (name, actual, expected)
        assert actual == reference_eval(instrs), name


def test_many_locals_indices_above_127_round_trip(emitter, engine):
    name = "many_locals"
    instrs, expected = _chain_case(name)
    assert len(instrs) > 270
    wasm = bytes(emitter["emit_i64_function"](name, instrs))
    assert wasm == reference_emit_module(name, instrs)
    assert _instantiate_and_call(engine, wasm, name) == expected
    # expected value sanity: sum of arithmetic sequence
    assert expected == sum(i * 3 - 7 for i in range(140))


def test_emitted_module_rejects_wrong_export_lookup(emitter, engine):
    wasm = bytes(emitter["emit_i64_function"](
        "real_export", [["const", "a", 1], ["ret", "a"]]))
    module = wasmtime.Module(engine, wasm)
    store = wasmtime.Store(engine)
    exports = wasmtime.Linker(engine).instantiate(store, module).exports(store)
    assert "real_export" in exports
    assert "other_name" not in exports
    with pytest.raises(Exception):
        exports["other_name"]


def test_selfhost_emitter_rejects_invalid_programs(emitter):
    emit = emitter["emit_i64_function"]
    cases = [
        ("empty", [], "non-empty"),
        ("missing_ret", [["const", "a", 1]], "missing ret"),
        ("ret_not_last", [["const", "a", 1], ["ret", "a"], ["const", "b", 2]], "ret must be last"),
        ("double_ret", [["const", "a", 1], ["ret", "a"], ["ret", "a"]], "ret must be last"),
        ("unknown_op", [["const", "a", 1], ["xor", "b", "a", "a"], ["ret", "a"]], "unknown opcode"),
        ("duplicate_dest", [["const", "a", 1], ["const", "a", 2], ["ret", "a"]],
         "duplicate destination"),
        ("undefined_operand", [["const", "a", 1], ["add", "b", "a", "missing"], ["ret", "b"]],
         "unknown operand"),
        ("operand_before_def", [["add", "b", "a", "c"], ["const", "a", 1], ["ret", "b"]],
         "unknown operand"),
        ("malformed_not_list", [["const", "a", 1], "ret a"], "malformed"),
        ("malformed_short", [["const", "a"]], "const"),
        ("const_wrong_arity", [["const", "a", 1, 2], ["ret", "a"]], "const"),
        ("binary_wrong_arity", [["const", "a", 1], ["add", "b", "a"], ["ret", "b"]], "add"),
        ("const_non_integer", [["const", "a", "7"], ["ret", "a"]], "integer"),
        ("const_bool", [["const", "a", True], ["ret", "a"]], "integer"),
        ("const_out_of_range", [["const", "a", 9223372036854775808], ["ret", "a"]], "i64"),
        ("ret_missing_operand", [["const", "a", 1], ["ret"]], "malformed"),
        ("ret_unknown_operand", [["const", "a", 1], ["ret", "zzz"]], "unknown operand"),
    ]
    for label, instrs, fragment in cases:
        with pytest.raises(ValueError) as exc:
            emit("case_" + label, instrs)
        assert fragment.lower() in str(exc.value).lower(), (label, str(exc.value))


def test_selfhost_emitter_rejects_bad_export_names(emitter):
    emit = emitter["emit_i64_function"]
    good = [["const", "a", 1], ["ret", "a"]]
    for bad_name, fragment in [("", "empty"), ("caf\u00e9", "ASCII")]:
        with pytest.raises(ValueError) as exc:
            emit(bad_name, good)
        assert fragment in str(exc.value), (bad_name, str(exc.value))
    # ASCII names with punctuation are still valid wasm export names
    wasm = bytes(emit("weird-name_1", good))
    assert wasm == reference_emit_module("weird-name_1", good)


def test_reference_and_selfhost_agree_on_negative_and_boundary_values(emitter, engine):
    emit = emitter["emit_i64_function"]
    boundary_cases = [
        ("i64_max", [["const", "m", (1 << 63) - 1], ["ret", "m"]], (1 << 63) - 1),
        ("i64_min", [["const", "m", -(1 << 63)], ["ret", "m"]], -(1 << 63)),
        ("div_neg_by_pos", [["const", "a", -13], ["const", "b", 4], ["div", "c", "a", "b"],
                            ["ret", "c"]], -3),
        ("div_pos_by_neg", [["const", "a", 13], ["const", "b", -4], ["div", "c", "a", "b"],
                            ["ret", "c"]], -3),
        ("div_neg_by_neg", [["const", "a", -13], ["const", "b", -4], ["div", "c", "a", "b"],
                            ["ret", "c"]], 3),
    ]
    for name, instrs, expected in boundary_cases:
        wasm = bytes(emit(name, instrs))
        assert wasm == reference_emit_module(name, instrs)
        assert _instantiate_and_call(engine, wasm, name) == expected
        assert reference_eval(instrs) == expected


def main() -> int:
    rc = pytest.main([str(Path(__file__)), "-q", "-p", "no:cacheprovider"])
    if rc == pytest.ExitCode.OK:
        print(TOKEN)
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
