"""Generate, validate and execute actual WASM numeric/CFG functions."""
from pathlib import Path
import sys

import pytest
import wasmtime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.wasm_gen import WasmError, generate_wasm, generate_wat
from whisper_lang.ir.wir import (
    BoolType, Constant, FloatType, Function, Instruction, IntType,
    Module, Operand, StringType, UnitType, const_bool, const_float, const_int,
)


def instance(module):
    data = generate_wasm(module)
    assert data[:8] == b"\x00asm\x01\x00\x00\x00"
    engine = wasmtime.Engine()
    wasmtime.Module.validate(engine, data)
    store = wasmtime.Store(engine)
    compiled = wasmtime.Module(engine, data)
    return store, wasmtime.Instance(store, compiled, []).exports(store), data


def arithmetic(name="add", ty=None, op="add"):
    ty = IntType() if ty is None else ty
    a, b, result = Operand("a", ty), Operand("b", ty), Operand("result", ty)
    fn = Function(name, [a, b], ty)
    block = fn.add_block("entry")
    block.add(Instruction(op, result, (a, b), ty))
    block.add(Instruction("ret", args=(result,)))
    return fn


def test_numeric_calls_exports_and_real_binary_sections(tmp_path):
    module = Module("numeric")
    module.add_function(arithmetic())
    module.add_function(arithmetic("float", FloatType(), "mul"))
    module.add_function(arithmetic("unsigned", IntType(32, False), "div"))
    fn = module.add_function(Function("twice", [Operand("x", IntType())], IntType()))
    block = fn.add_block("entry")
    result = Operand("r", IntType())
    block.add(Instruction("call", result, ("@add", fn.params[0], fn.params[0]), IntType()))
    block.add(Instruction("ret", args=(result,)))
    store, exports, data = instance(module)
    assert exports["add"](store, 10, 32) == 42
    assert exports["twice"](store, -7) == -14
    assert exports["float"](store, 1.25, 4.0) == 5.0
    assert exports["unsigned"](store, -2, 2) == 2147483647
    target = tmp_path / "numeric.wasm"
    target.write_bytes(data)
    assert wasmtime.Module(wasmtime.Engine(), target.read_bytes()).exports
    sections = []
    index = 8
    while index < len(data):
        sections.append(data[index])
        index += 1
        length, shift = 0, 0
        while True:
            byte = data[index]
            index += 1
            length |= (byte & 127) << shift
            if byte < 128:
                break
            shift += 7
        index += length
    assert {1, 3, 7, 10}.issubset(sections) and index == len(data)
    assert generate_wat(module) == generate_wat(module)


def test_conditional_branch_and_join_phi_execute_both_paths():
    module = Module()
    flag = Operand("flag", BoolType())
    fn = module.add_function(Function("choose", [flag], IntType()))
    entry, yes, no, join = [fn.add_block(name) for name in ("entry", "yes", "no", "join")]
    entry.add(Instruction("cond_br", args=(flag, "yes", "no")))
    yes.add(Instruction("br", args=("join",)))
    no.add(Instruction("br", args=("join",)))
    value = Operand("v", IntType())
    join.add(Instruction("phi", value, (const_int(17), const_int(-9)),
                         IntType(), {"blocks": ["yes", "no"]}))
    join.add(Instruction("ret", args=(value,)))
    store, exports, _data = instance(module)
    assert exports["choose"](store, 1) == 17
    assert exports["choose"](store, 0) == -9


def test_loop_parallel_phi_assignment_and_numeric_condition():
    module = Module()
    integer = IntType()
    n = Operand("n", integer)
    fn = module.add_function(Function("swap", [n], integer))
    entry, head, body, exit_block = [fn.add_block(label) for label in ("entry", "head", "body", "exit")]
    entry.add(Instruction("br", args=("head",)))
    a, b, i, following = [Operand(name, integer) for name in ("a", "b", "i", "next")]
    for result, initial, back in ((a, const_int(1), b), (b, const_int(2), a),
                                  (i, const_int(0), following)):
        head.add(Instruction("phi", result, (initial, back), integer,
                             {"blocks": ["entry", "body"]}))
    condition = Operand("condition", BoolType())
    head.add(Instruction("lt", condition, (i, n), BoolType()))
    head.add(Instruction("cond_br", args=(condition, "body", "exit")))
    body.add(Instruction("add", following, (i, const_int(1)), integer))
    body.add(Instruction("br", args=("head",)))
    scaled, result = Operand("scaled", integer), Operand("result", integer)
    exit_block.add(Instruction("mul", scaled, (a, const_int(100)), integer))
    exit_block.add(Instruction("add", result, (scaled, b), integer))
    exit_block.add(Instruction("ret", args=(result,)))
    store, exports, _data = instance(module)
    assert exports["swap"](store, 0) == 102
    assert exports["swap"](store, 1) == 201
    assert exports["swap"](store, 2) == 102
    assert exports["swap"](store, 11) == 201


def test_unit_boolean_unsigned_constant_and_runtime_trap():
    module = Module()
    fn = module.add_function(Function("unit", [], UnitType()))
    fn.add_block("entry").add(Instruction("ret"))
    boolean = module.add_function(Function("truth", [], BoolType()))
    result = Operand("r", BoolType())
    boolean.add_block("entry").add(Instruction("not", result, (const_bool(False),), BoolType()))
    boolean.entry.add(Instruction("ret", args=(result,)))
    unsigned = module.add_function(Function("max", [], IntType(32, False)))
    unsigned.add_block("entry").add(Instruction("ret", args=(Constant(4294967295, unsigned.ret_type),)))
    module.add_function(arithmetic("divide", op="div"))
    store, exports, _data = instance(module)
    assert exports["unit"](store) is None
    assert exports["truth"](store) == 1
    assert exports["max"](store) == -1  # Wasm host ABI exposes i32 bit patterns as signed integers.
    assert exports["divide"](store, -7, 2) == -3
    with pytest.raises(wasmtime.Trap):
        exports["divide"](store, 5, 0)


def test_bad_ssa_dominance_and_missing_phi_incoming_rejected():
    module = Module()
    flag = Operand("flag", BoolType())
    fn = module.add_function(Function("bad", [flag], IntType()))
    entry, yes, no, join = [fn.add_block(name) for name in ("entry", "yes", "no", "join")]
    entry.add(Instruction("cond_br", args=(flag, "yes", "no")))
    value = Operand("v", IntType())
    yes.add(Instruction("const", value, (const_int(1),), IntType()))
    yes.add(Instruction("br", args=("join",)))
    no.add(Instruction("br", args=("join",)))
    join.add(Instruction("ret", args=(value,)))
    with pytest.raises(WasmError, match="dominated"):
        generate_wat(module)
    merged = Operand("merged", IntType())
    join.instructions = [Instruction("phi", merged, (value,), IntType(), {"blocks": ["yes"]})]
    join.terminator = Instruction("ret", args=(merged,))
    with pytest.raises(WasmError, match="predecessor"):
        generate_wat(module)


@pytest.mark.parametrize("invalid", ["type", "opcode", "constant", "return", "target"])
def test_unsupported_or_malformed_wir_fails_explicitly(invalid):
    module = Module()
    fn = module.add_function(arithmetic())
    if invalid == "type":
        fn.params[0] = Operand("a", StringType())
    elif invalid == "opcode":
        fn.entry.instructions[0].op = "str_concat"
    elif invalid == "constant":
        fn.entry.instructions[0].args = (const_int(1 << 80), fn.params[1])
    elif invalid == "return":
        fn.entry.terminator.args = (const_float(2),)
    else:
        fn.entry.terminator = Instruction("br", args=("missing",))
    with pytest.raises(WasmError):
        generate_wat(module)


def main() -> int:
    rc = pytest.main([__file__, "-q"])
    if rc == 0:
        print("WHISP067_WASM_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
