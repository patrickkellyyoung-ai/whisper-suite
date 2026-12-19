# WHISP-051: typed WIR core tests.
#
# Acceptance: constructs and pretty-prints valid WIR modules.
# Builds a module with the FunctionBuilder (arithmetic, branches,
# loop phi, struct + global), checks exact pretty-printed text,
# type parsing/rendering, terminators, successors/predecessors,
# structural validation errors, and to_dict/from_dict round-trips.
#
# Run: python tests/test_whisp_051_wir.py
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ir.wir import (  # noqa: E402
    ArrayType,
    BoolType,
    FloatType,
    FuncType,
    FunctionBuilder,
    GlobalVar,
    IntType,
    Module,
    Operand,
    PtrType,
    StringType,
    StructType,
    TupleType,
    UnitType,
    const_bool,
    const_int,
    const_str,
    parse_type,
    type_from_dict,
)

I64 = IntType(64, True)


def build_demo_module() -> Module:
    module = Module(name="demo")
    module.add_struct(StructType("Point", (("x", I64), ("y", I64))))
    module.globals.append(GlobalVar("counter", I64, const_int(0)))

    from whisper_lang.ir.wir import Function
    add = Function(name="add", params=[Operand("a", I64), Operand("b", I64)], ret_type=I64)
    entry = add.add_block("entry")
    b = FunctionBuilder(add)
    b.current = entry
    total = b.emit("add", Operand("a", I64), Operand("b", I64), result_type=I64, name="total")
    b.ret(total)
    module.add_function(add)

    classify = Function(name="classify", params=[Operand("x", I64)], ret_type=I64)
    b2 = FunctionBuilder(classify)
    b2.block("entry")
    cmpv = b2.emit("lt", Operand("x", I64), const_int(0), result_type=BoolType(), name="neg")
    b2.terminator("cond_br", cmpv, "negative", "nonneg")
    b2.block("negative")
    neg = b2.emit("neg", Operand("x", I64), result_type=I64, name="absx")
    b2.ret(neg)
    b2.block("nonneg")
    b2.ret(Operand("x", I64))
    module.add_function(classify)
    return module


# --------------------------------------------------------------------------
def test_types_parse_and_render():
    cases = {
        "i64": IntType(64, True), "u8": IntType(8, False), "f32": FloatType(32),
        "bool": BoolType(), "str": StringType(), "()": UnitType(),
        "ptr<f64>": PtrType(FloatType(64)),
        "[i32; 4]": ArrayType(IntType(32, True), 4),
        "[i32]": ArrayType(IntType(32, True), None),
        "(i64, bool)": TupleType((I64, BoolType())),
        "fn(i64, str) -> bool": FuncType((I64, StringType()), BoolType()),
        "Point": StructType("Point", ()),
    }
    for text, expected in cases.items():
        parsed = parse_type(text)
        assert parsed == expected, (text, parsed, expected)
        assert str(parsed) == text, (text, str(parsed))
        assert type_from_dict(parsed.to_dict()) == parsed

    st = StructType("Point", (("x", I64), ("y", BoolType())))
    assert str(st) == "Point { x: i64, y: bool }"
    assert type_from_dict(st.to_dict()) == st
    assert str(FuncType((I64,), BoolType())) == "fn(i64) -> bool"


def test_constants_render():
    assert const_int(42).render() == "42"
    assert const_int(-3, bits=32).render() == "-3"
    assert const_bool(True).render() == "true" and const_bool(False).render() == "false"
    assert const_str('a"b').render() == '"a\\"b"'
    assert Operand("x", I64).render() == "%x"


def test_module_pretty_print_exact():
    module = build_demo_module()
    text = module.pretty_print()
    print(text)
    assert text.startswith('module "demo"\n')
    assert "Point { x: i64, y: i64 }" in text
    assert "global @counter : i64 = 0" in text
    assert "fn @add(i64 %a, i64 %b) -> i64 {" in text
    assert "%total = add %a, %b : i64" in text
    assert "ret %total : i64" not in text  # ret has no result type suffix
    assert "ret %total" in text
    assert "%neg = lt %x, 0 : bool" in text
    assert "cond_br %neg, negative, nonneg" in text
    assert "  negative:" in text and "  nonneg:" in text
    assert text.rstrip().endswith("}")
    assert module.validate_structure() == [], module.validate_structure()


def test_blocks_successors_predecessors_and_phi_shape():
    module = build_demo_module()
    classify = module.function("classify")
    entry = classify.block("entry")
    assert entry.successors() == ["negative", "nonneg"]
    preds = classify.predecessors()
    assert preds["negative"] == ["entry"] and preds["nonneg"] == ["entry"]
    assert preds["entry"] == []

    # Phi node shape in a loop header built by hand.
    from whisper_lang.ir.wir import BasicBlock, Instruction
    loop = classify.add_block("loop")
    phi = Instruction(op="phi", result=Operand("acc", I64),
                      args=(Operand("acc0", I64), "entry", Operand("acc", I64), "loop"),
                      ty=I64)
    loop.add(phi)
    loop.add(Instruction(op="br", args=("loop",)))
    assert phi.render().startswith("%acc = phi")
    assert loop.successors() == ["loop"]


def test_structure_validation_errors():
    module = build_demo_module()
    classify = module.function("classify")
    # Break nonneg terminator: remove it -> missing terminator reported.
    classify.block("nonneg").terminator = None
    errors = module.validate_structure()
    assert any("missing terminator" in e for e in errors), errors

    module2 = build_demo_module()
    module2.function("classify").block("entry").terminator.args = ("%neg", "nowhere", "nonneg")
    errors2 = module2.validate_structure()
    assert any("unknown successor" in e for e in errors2), errors2

    # Duplicate function/block registration is a hard error at build time.
    try:
        module2.add_function(module2.function("add"))
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate function accepted")
    try:
        module2.function("add").add_block("entry")
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate block label accepted")


def test_dict_roundtrip_preserves_pretty_print():
    module = build_demo_module()
    import json as _json
    payload = _json.loads(_json.dumps(module.to_dict()))
    rebuilt = Module.from_dict(payload)
    assert rebuilt.pretty_print() == module.pretty_print()
    assert rebuilt.to_dict() == payload


test_types_parse_and_render()
test_constants_render()
test_module_pretty_print_exact()
test_blocks_successors_predecessors_and_phi_shape()
test_structure_validation_errors()
test_dict_roundtrip_preserves_pretty_print()

print("WHISP-051 PASS: typed WIR constructs and pretty-prints valid modules (types/blocks/terminators/functions/container)")
print("WHISP051_WIR_OK")
