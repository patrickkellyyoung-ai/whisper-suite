"""WHISP-052: HIR-to-WIR expression & call lowering - the lowered WIR instruction sequences.

Instruction sequences are compared as exact (op, result, args, type) tuples,
so evaluation order, operand order and SSA numbering are all pinned. The output
is also checked three independent ways: a hand-written SSA walker (defined
before use, no duplicate defs, constants only inside ``const``), the project's
real WIR verifier (via a small adapter, because the verifier uses its own data
model), and the project's real constant-folding optimizer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend import ast_nodes as A  # noqa: E402
from whisper_lang.ir import verifier as V  # noqa: E402
from whisper_lang.ir.lower_expr import (  # noqa: E402
    ExprLowerer,
    HBinary,
    HCall,
    HCast,
    HCompare,
    HField,
    HIndex,
    HList,
    HLit,
    HLogical,
    HPipe,
    HStruct,
    HUnary,
    HVar,
    LoweringError,
    from_ast,
    lower_function,
)
from whisper_lang.ir.opt_const import fold_constants  # noqa: E402
from whisper_lang.ir.wir import (  # noqa: E402
    ArrayType,
    BoolType,
    Constant,
    Function,
    FunctionBuilder,
    FuncType,
    IntType,
    Module,
    Operand,
    StringType,
    StructType,
    UnitType,
    FloatType,
    render_value,
)

I64, I32, I8, U8 = IntType(64, True), IntType(32, True), IntType(8, True), IntType(8, False)
F64, BOOL, STR, UNIT = FloatType(64), BoolType(), StringType(), UnitType()
POINT = StructType("Point", (("x", I64), ("y", I64)))
SIG_II_I = FuncType((I64, I64), I64)
SIG_I_I = FuncType((I64,), I64)
SIG_V_I = FuncType((), I64)


def shape(fn: Function):
    """The entry block as exact (op, result, args, type) tuples, terminator last."""
    block = fn.entry
    rows = list(block.instructions) + ([block.terminator] if block.terminator else [])
    return [(i.op, i.result.name if i.result else None, tuple(render_value(a) for a in i.args),
             str(i.ty) if i.ty is not None else None) for i in rows]


def lower(body, params=(), name="f"):
    return lower_function(name, list(params), body)


def code(body, params=()):
    with pytest.raises(LoweringError) as exc:
        lower(body, params)
    return exc.value.code


# --- exact instruction sequences -------------------------------------------------------------------------

def test_literals_lower_to_const_instructions_of_the_right_type():
    assert shape(lower(HLit(7, I64))) == [("const", "t0", ("7",), "i64"), ("ret", None, ("%t0",), None)]
    assert shape(lower(HLit(2.5, F64)))[0] == ("const", "t0", ("2.5",), "f64")
    assert shape(lower(HLit(True, BOOL)))[0] == ("const", "t0", ("true",), "bool")
    assert shape(lower(HLit("hi", STR)))[0] == ("const", "t0", ('"hi"',), "str")
    assert shape(lower(HLit(-3, I32)))[0] == ("const", "t0", ("-3",), "i32")
    unit = lower(HLit(None, UNIT))
    assert shape(unit) == [("const", "t0", ("()",), "()"), ("ret", None, (), None)] and str(unit.ret_type) == "()"


def test_arithmetic_respects_precedence_structure_and_numbers_values_in_order():
    body = HBinary("add", HVar("a", I64), HBinary("mul", HVar("b", I64), HLit(2, I64)))
    assert shape(lower(body, [("a", I64), ("b", I64)])) == [
        ("const", "t0", ("2",), "i64"),
        ("mul", "t1", ("%b", "%t0"), "i64"),
        ("add", "t2", ("%a", "%t1"), "i64"),
        ("ret", None, ("%t2",), None)]


def test_left_nested_operations_lower_inside_out_left_to_right():
    x = lambda n: HVar(n, I64)  # noqa: E731
    body = HBinary("sub", HBinary("sub", x("a"), x("b")), x("c"))
    assert [r[:3] for r in shape(lower(body, [("a", I64), ("b", I64), ("c", I64)]))] == [
        ("sub", "t0", ("%a", "%b")), ("sub", "t1", ("%t0", "%c")), ("ret", None, ("%t1",))]


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div", "rem"])
@pytest.mark.parametrize("ty", [I64, I32, F64])
def test_every_arithmetic_op_on_every_numeric_type(op, ty):
    fn = lower(HBinary(op, HVar("a", ty), HVar("b", ty)), [("a", ty), ("b", ty)])
    assert shape(fn)[0] == (op, "t0", ("%a", "%b"), str(ty)) and fn.ret_type == ty


@pytest.mark.parametrize("op", ["shl", "shr", "and", "or", "xor"])
def test_bitwise_ops_on_integers(op):
    fn = lower(HBinary(op, HVar("a", I64), HVar("b", I64)), [("a", I64), ("b", I64)])
    assert shape(fn)[0] == (op, "t0", ("%a", "%b"), "i64")


@pytest.mark.parametrize("op", ["eq", "ne", "lt", "le", "gt", "ge"])
def test_every_comparison_yields_bool(op):
    fn = lower(HCompare(op, HVar("a", I64), HVar("b", I64)), [("a", I64), ("b", I64)])
    assert shape(fn)[0] == (op, "t0", ("%a", "%b"), "bool") and fn.ret_type == BOOL


def test_equality_works_on_bool_and_str_but_ordering_does_not():
    for ty in (BOOL, STR):
        fn = lower(HCompare("eq", HVar("a", ty), HVar("b", ty)), [("a", ty), ("b", ty)])
        assert shape(fn)[0][0] == "eq"
        assert code(HCompare("lt", HVar("a", ty), HVar("b", ty)), [("a", ty), ("b", ty)]) == "L001"
    assert code(HCompare("eq", HVar("a", UNIT), HVar("b", UNIT)), [("a", UNIT), ("b", UNIT)]) == "L001"


def test_unary_operators():
    assert shape(lower(HUnary("neg", HVar("a", I64)), [("a", I64)]))[0] == ("neg", "t0", ("%a",), "i64")
    assert shape(lower(HUnary("neg", HVar("a", F64)), [("a", F64)]))[0] == ("neg", "t0", ("%a",), "f64")
    assert shape(lower(HUnary("not", HVar("a", BOOL)), [("a", BOOL)]))[0] == ("not", "t0", ("%a",), "bool")
    assert code(HUnary("neg", HVar("a", U8)), [("a", U8)]) == "L001"          # no negation of unsigned
    assert code(HUnary("neg", HVar("a", BOOL)), [("a", BOOL)]) == "L001"
    assert code(HUnary("not", HVar("a", I64)), [("a", I64)]) == "L001"
    assert code(HUnary("flip", HVar("a", I64)), [("a", I64)]) == "L003"


def test_string_plus_is_str_concat_and_other_string_ops_are_rejected():
    fn = lower(HBinary("add", HLit("a", STR), HVar("s", STR)), [("s", STR)])
    assert [r[0] for r in shape(fn)] == ["const", "str_concat", "ret"]
    assert shape(fn)[1] == ("str_concat", "t1", ("%t0", "%s"), "str")
    assert code(HBinary("sub", HVar("a", STR), HVar("b", STR)), [("a", STR), ("b", STR)]) == "L001"


def test_operand_type_discipline():
    assert code(HBinary("add", HVar("a", I64), HVar("b", I32)), [("a", I64), ("b", I32)]) == "L001"
    assert code(HBinary("add", HVar("a", I64), HVar("b", F64)), [("a", I64), ("b", F64)]) == "L001"
    assert code(HBinary("add", HVar("a", BOOL), HVar("b", BOOL)), [("a", BOOL), ("b", BOOL)]) == "L001"
    assert code(HBinary("shl", HVar("a", F64), HVar("b", F64)), [("a", F64), ("b", F64)]) == "L001"
    assert code(HBinary("and", HVar("a", F64), HVar("b", F64)), [("a", F64), ("b", F64)]) == "L001"
    assert code(HBinary("pow", HVar("a", I64), HVar("b", I64)), [("a", I64), ("b", I64)]) == "L003"
    assert code(HCompare("spaceship", HVar("a", I64), HVar("b", I64)), [("a", I64), ("b", I64)]) == "L003"
    assert shape(lower(HBinary("and", HVar("a", BOOL), HVar("b", BOOL)), [("a", BOOL), ("b", BOOL)]))[0][0] == "and"


# --- evaluation order -------------------------------------------------------------------------------------------

def test_operands_and_arguments_evaluate_left_to_right():
    f = HCall("f", (), SIG_V_I)
    g = HCall("g", (), SIG_V_I)
    ops = [(r[0], r[2]) for r in shape(lower(HBinary("sub", f, g)))]
    assert ops[:3] == [("call", ("@f",)), ("call", ("@g",)), ("sub", ("%t0", "%t1"))]
    h = HCall("h", (f, g, HLit(1, I64)), FuncType((I64, I64, I64), I64))
    seq = [(r[0], r[2][0] if r[0] == "call" else None) for r in shape(lower(h))]
    assert [s for s in seq if s[0] == "call"] == [("call", "@f"), ("call", "@g"), ("call", "@h")]


# --- calls -------------------------------------------------------------------------------------------------------------

def test_call_golden_sequence_and_result_type():
    body = HCall("add", (HVar("a", I64), HLit(5, I64)), SIG_II_I)
    assert shape(lower(body, [("a", I64)])) == [
        ("const", "t0", ("5",), "i64"), ("call", "t1", ("@add", "%a", "%t0"), "i64"), ("ret", None, ("%t1",), None)]


def test_call_arity_and_argument_types_are_checked():
    assert code(HCall("add", (HVar("a", I64),), SIG_II_I), [("a", I64)]) == "L006"
    assert code(HCall("add", (HVar("a", I64), HVar("b", I64), HVar("c", I64)), SIG_II_I),
                [("a", I64), ("b", I64), ("c", I64)]) == "L006"
    assert code(HCall("add", (HVar("a", I64), HVar("b", F64)), SIG_II_I), [("a", I64), ("b", F64)]) == "L006"


def test_unit_returning_calls_return_unit():
    fn = lower(HCall("log", (HVar("s", STR),), FuncType((STR,), UNIT)), [("s", STR)])
    assert fn.ret_type == UNIT and shape(fn)[0] == ("call", "t0", ("@log", "%s"), "()") and shape(fn)[-1] == ("ret", None, (), None)


def test_nested_calls_use_inner_results_as_arguments():
    inner = HCall("inc", (HVar("a", I64),), SIG_I_I)
    outer = HCall("inc", (inner,), SIG_I_I)
    assert [r[:3] for r in shape(lower(outer, [("a", I64)]))] == [
        ("call", "t0", ("@inc", "%a")), ("call", "t1", ("@inc", "%t0")), ("ret", None, ("%t1",))]


# --- pipes -------------------------------------------------------------------------------------------------------------

def test_pipe_makes_the_left_value_the_first_argument():
    body = HPipe(HVar("x", I64), HCall("inc", (), SIG_I_I))
    assert [r[:3] for r in shape(lower(body, [("x", I64)]))] == [("call", "t0", ("@inc", "%x")), ("ret", None, ("%t0",))]
    body2 = HPipe(HVar("x", I64), HCall("add", (HLit(3, I64),), SIG_II_I))
    assert [r[:3] for r in shape(lower(body2, [("x", I64)]))][:2] == [("const", "t0", ("3",)), ("call", "t1", ("@add", "%x", "%t0"))]


def test_pipe_chains_run_stage_by_stage_and_pipe_input_is_evaluated_first_and_once():
    chain = HPipe(HPipe(HVar("x", I64), HCall("inc", (), SIG_I_I)), HCall("inc", (), SIG_I_I))
    assert [r[:3] for r in shape(lower(chain, [("x", I64)]))][:2] == [("call", "t0", ("@inc", "%x")), ("call", "t1", ("@inc", "%t0"))]
    first = HCall("make", (), SIG_V_I)
    piped = HPipe(first, HCall("add", (HCall("other", (), SIG_V_I),), SIG_II_I))
    calls = [r[2][0] for r in shape(lower(piped)) if r[0] == "call"]
    assert calls == ["@make", "@other", "@add"]                        # piped value first, once; then the stage's arguments


def test_pipe_type_errors_are_reported_as_call_errors():
    assert code(HPipe(HVar("s", STR), HCall("inc", (), SIG_I_I)), [("s", STR)]) == "L006"


# --- structs ------------------------------------------------------------------------------------------------------------

def test_struct_literal_evaluates_in_source_order_but_initialises_in_declaration_order():
    f, g = HCall("f", (), SIG_V_I), HCall("g", (), SIG_V_I)
    fn = lower(HStruct(POINT, (("y", f), ("x", g))))                    # written y first, declared x first
    ops = [(r[0], r[2]) for r in shape(fn)]
    assert [o for o, _ in ops] == ["call", "call", "alloc", "field_set", "field_set", "ret"]
    assert ops[0][1] == ("@f",) and ops[1][1] == ("@g",)                # evaluation: source order (y's f, then x's g)
    assert [a[1] for o, a in ops if o == "field_set"] == ["x", "y"]     # initialisation: declaration order
    assert fn.ret_type == POINT
    alloc = [i for i in fn.entry.instructions if i.op == "alloc"][0]
    assert alloc.attrs == {"struct": "Point"} and alloc.ty == POINT


def test_struct_field_set_values_are_the_right_ssa_values():
    fn = lower(HStruct(POINT, (("x", HLit(1, I64)), ("y", HLit(2, I64)))))
    rows = shape(fn)
    assert rows[0] == ("const", "t0", ("1",), "i64") and rows[1] == ("const", "t1", ("2",), "i64")
    assert rows[2][:2] == ("alloc", "t2")
    assert rows[3][:3] == ("field_set", None, ("%t2", "x", "%t0")) and rows[4][:3] == ("field_set", None, ("%t2", "y", "%t1"))


def test_struct_literal_errors():
    one, two = HLit(1, I64), HLit(2, I64)
    assert code(HStruct(POINT, (("x", one),))) == "L005"                          # missing y
    assert code(HStruct(POINT, (("x", one), ("y", two), ("z", one)))) == "L005"   # unknown z
    assert code(HStruct(POINT, (("x", one), ("x", two), ("y", two)))) == "L005"   # repeated x
    assert code(HStruct(POINT, (("x", one), ("y", HLit(2.0, F64))))) == "L005"    # wrong field type


def test_field_access():
    p = HVar("p", POINT)
    fn = lower(HField(p, "y"), [("p", POINT)])
    assert shape(fn)[0] == ("field_get", "t0", ("%p", "y"), "i64") and fn.ret_type == I64
    assert code(HField(p, "z"), [("p", POINT)]) == "L005"
    assert code(HField(HVar("n", I64), "x"), [("n", I64)]) == "L005"
    nested = StructType("Line", (("a", POINT), ("b", POINT)))
    fn2 = lower(HField(HField(HVar("l", nested), "b"), "x"), [("l", nested)])
    assert [r[:3] for r in shape(fn2)][:2] == [("field_get", "t0", ("%l", "b")), ("field_get", "t1", ("%t0", "x"))]


# --- collections ---------------------------------------------------------------------------------------------------------

def test_list_literal_allocates_then_stores_each_item_at_its_index():
    fn = lower(HList((HLit(10, I64), HLit(20, I64), HLit(30, I64))))
    ops = [r[0] for r in shape(fn)]
    assert ops == ["const", "const", "const", "alloc", "const", "store", "const", "store", "const", "store", "ret"]
    rows = shape(fn)
    assert rows[3] == ("alloc", "t3", (), "[i64; 3]")
    assert rows[4] == ("const", "t4", ("0",), "i64") and rows[5][:3] == ("store", None, ("%t3", "%t4", "%t0"))
    assert rows[6] == ("const", "t5", ("1",), "i64") and rows[7][:3] == ("store", None, ("%t3", "%t5", "%t1"))
    assert rows[8] == ("const", "t6", ("2",), "i64") and rows[9][:3] == ("store", None, ("%t3", "%t6", "%t2"))  # stores define no name
    assert fn.ret_type == ArrayType(I64, 3)


def test_list_items_evaluate_in_order_and_types_must_agree():
    f, g = HCall("f", (), SIG_V_I), HCall("g", (), SIG_V_I)
    calls = [r[2][0] for r in shape(lower(HList((f, g, f)))) if r[0] == "call"]
    assert calls == ["@f", "@g", "@f"]
    assert code(HList((HLit(1, I64), HLit("x", STR)))) == "L001"
    assert code(HList((HLit(1, I64), HLit(2, I32)))) == "L001"
    assert code(HList((HLit(1, I64), HLit(2, I64)), elem_ty=F64)) == "L001"


def test_empty_list_needs_an_explicit_element_type():
    assert code(HList(())) == "L007"
    fn = lower(HList((), elem_ty=STR))
    assert shape(fn)[0] == ("alloc", "t0", (), "[str; 0]") and fn.ret_type == ArrayType(STR, 0)


def test_indexing():
    arr = ArrayType(I64, 4)
    fn = lower(HIndex(HVar("a", arr), HVar("i", I64)), [("a", arr), ("i", I64)])
    assert shape(fn)[0] == ("index", "t0", ("%a", "%i"), "i64") and fn.ret_type == I64
    assert code(HIndex(HVar("a", arr), HLit(1.5, F64)), [("a", arr)]) == "L001"
    assert code(HIndex(HVar("n", I64), HLit(0, I64)), [("n", I64)]) == "L001"
    fn2 = lower(HIndex(HList((HLit(7, I64), HLit(8, I64))), HLit(1, I64)))
    assert [r[0] for r in shape(fn2)][-2:] == ["index", "ret"]


# --- casts, literals, variables, logical -------------------------------------------------------------------------------------

def test_casts_between_numbers_only():
    assert shape(lower(HCast(HVar("a", I32), F64), [("a", I32)]))[0] == ("cast", "t0", ("%a",), "f64")
    assert shape(lower(HCast(HVar("a", F64), I64), [("a", F64)]))[0] == ("cast", "t0", ("%a",), "i64")
    assert code(HCast(HVar("a", BOOL), I64), [("a", BOOL)]) == "L001"
    assert code(HCast(HVar("a", I64), STR), [("a", I64)]) == "L001"


@pytest.mark.parametrize("value,ty,ok", [(127, I8, True), (128, I8, False), (-128, I8, True), (-129, I8, False),
                                          (255, U8, True), (256, U8, False), (-1, U8, False),
                                          (2 ** 63 - 1, I64, True), (2 ** 63, I64, False), (-2 ** 63, I64, True)])
def test_integer_literals_must_fit_their_type(value, ty, ok):
    if ok:
        assert shape(lower(HLit(value, ty)))[0][2] == (str(value),)
    else:
        assert code(HLit(value, ty)) == "L004"


@pytest.mark.parametrize("lit", [HLit(True, I64), HLit(1.5, I64), HLit("1", I64), HLit(1, BOOL), HLit(0, BOOL),
                                 HLit(1, STR), HLit(True, F64), HLit("x", F64), HLit(5, UNIT)])
def test_literal_value_must_match_its_type(lit):
    assert code(lit) == "L001"


def test_integer_literals_may_initialise_floats():
    assert shape(lower(HLit(3, F64)))[0] == ("const", "t0", ("3.0",), "f64")


def test_variables():
    assert code(HVar("nope", I64)) == "L002"
    assert code(HVar("a", F64), [("a", I64)]) == "L001"
    fn = lower(HBinary("add", HVar("a", I64), HVar("a", I64)), [("a", I64)])
    assert shape(fn)[0] == ("add", "t0", ("%a", "%a"), "i64")          # a parameter is used directly, never copied


def test_short_circuit_logical_operators_are_deferred_to_control_flow_lowering():
    for op in ("and", "or"):
        with pytest.raises(LoweringError) as exc:
            lower(HLogical(op, HVar("a", BOOL), HVar("b", BOOL)), [("a", BOOL), ("b", BOOL)])
        assert exc.value.code == "L003" and "WHISP-053" in exc.value.message


def test_unknown_hir_nodes_and_deep_nesting_are_diagnostics_not_crashes():
    assert code(object()) == "L003"
    deep = HLit(1, I64)
    for _ in range(5000):
        deep = HBinary("add", deep, HLit(1, I64))
    assert code(deep) == "L008"
    ok = HLit(1, I64)
    for _ in range(100):
        ok = HBinary("add", ok, HLit(1, I64))
    assert len(lower(ok).entry.instructions) == 201


# --- independent checks of the output ---------------------------------------------------------------------------------------

SAMPLES = [
    (HBinary("add", HVar("a", I64), HBinary("mul", HVar("b", I64), HLit(2, I64))), [("a", I64), ("b", I64)]),
    (HCompare("lt", HVar("a", F64), HLit(1.5, F64)), [("a", F64)]),
    (HCall("add", (HVar("a", I64), HCall("inc", (HVar("a", I64),), SIG_I_I)), SIG_II_I), [("a", I64)]),
    (HStruct(POINT, (("x", HVar("a", I64)), ("y", HLit(2, I64)))), [("a", I64)]),
    (HField(HStruct(POINT, (("x", HLit(1, I64)), ("y", HLit(2, I64)))), "y"), []),
    (HIndex(HList((HLit(1, I64), HLit(2, I64))), HLit(0, I64)), []),
    (HPipe(HVar("a", I64), HCall("inc", (), SIG_I_I)), [("a", I64)]),
    (HCast(HBinary("add", HVar("a", I32), HLit(1, I32)), F64), [("a", I32)]),
    (HBinary("add", HLit("a", STR), HLit("b", STR)), []),
]


@pytest.mark.parametrize("body,params", SAMPLES)
def test_ssa_discipline_holds_for_every_sample(body, params):
    fn = lower(body, params)
    defined = {p.name for p in fn.params}
    rows = list(fn.entry.instructions) + [fn.entry.terminator]
    for ins in rows:
        for a in ins.args:
            assert not isinstance(a, Constant) or ins.op == "const", f"inline constant in {ins.op}"
            if isinstance(a, Operand):
                assert a.name in defined, f"{a.name} used before definition in {ins.op}"
        if ins.result is not None:
            assert ins.result.name not in defined, f"duplicate definition of {ins.result.name}"
            defined.add(ins.result.name)
    assert fn.entry.terminator.op == "ret" and len(fn.blocks) == 1
    assert Module().validate_structure() == [] and not _structure_errors(fn)


def _structure_errors(fn):
    m = Module("m")
    m.add_function(fn)
    return m.validate_structure()


def to_verifier(fn: Function) -> V.WIRFunction:
    """The WIR verifier has its own data model; adapt wir.Function to it (constants are not SSA values)."""
    def val(o: Operand) -> V.WIRValue:
        return V.WIRValue(o.render(), str(o.ty))

    insts = []
    for ins in list(fn.entry.instructions) + [fn.entry.terminator]:
        insts.append(V.WIRInst(op=ins.op, args=[val(a) for a in ins.args if isinstance(a, Operand)],
                               result=val(ins.result) if ins.result else None,
                               target_blocks=[a for a in ins.args if isinstance(a, str) and ins.op in ("br", "cond_br")]))
    return V.WIRFunction(fn.name, [val(p) for p in fn.params], "void" if isinstance(fn.ret_type, UnitType) else str(fn.ret_type),
                         [V.WIRBlock(fn.entry.label, insts)])


@pytest.mark.parametrize("body,params", SAMPLES)
def test_the_real_wir_verifier_accepts_the_lowered_functions(body, params):
    result = V.verify_function(to_verifier(lower(body, params)))
    assert result.ok, result.errors


def test_the_verifier_adapter_is_not_a_rubber_stamp():
    fn = lower(HBinary("add", HVar("a", I64), HLit(2, I64)), [("a", I64)])
    broken = to_verifier(fn)
    broken.blocks[0].insts.pop(0)                                       # drop the `const`: its use becomes undefined
    assert not V.verify_function(broken).ok
    mistyped = to_verifier(fn)
    mistyped.return_type = "f64"
    assert any("ret type" in e for e in V.verify_function(mistyped).errors)


def test_the_real_constant_folder_collapses_lowered_constant_expressions():
    body = HBinary("add", HLit(1, I64), HBinary("mul", HLit(2, I64), HLit(3, I64)))      # 1 + 2 * 3
    mod = Module("m")
    mod.add_function(lower(body))
    folded, _stats = fold_constants(mod)
    fn = folded.function("f")
    ret_arg = fn.entry.terminator.args[0]                                # the folder substitutes the constant into ret
    assert isinstance(ret_arg, Constant) and ret_arg.value == 7 and str(ret_arg.ty) == "i64"
    assert mod.function("f").entry.instructions[-1].op == "add"          # the input module was not mutated


def test_the_folder_keeps_runtime_operations_and_division_by_zero():
    body = HBinary("add", HVar("a", I64), HBinary("add", HLit(1, I64), HLit(2, I64)))     # a + (1 + 2)
    mod = Module("m")
    mod.add_function(lower(body, [("a", I64)]))
    fn = fold_constants(mod)[0].function("f")
    assert [i.op for i in fn.entry.instructions if i.op == "add"] == ["add"]            # only a + 3 remains
    trap = Module("t")
    trap.add_function(lower(HBinary("div", HLit(1, I64), HLit(0, I64))))
    assert any(i.op == "div" for i in fold_constants(trap)[0].function("f").entry.instructions)


def test_lowered_functions_round_trip_through_wir_serialisation_and_printing():
    fn = lower(SAMPLES[3][0], SAMPLES[3][1])
    again = Function.from_dict(fn.to_dict())
    assert again.render() == fn.render()
    mod = Module("m")
    mod.add_function(fn)
    assert "@f" in mod.pretty_print() and "alloc" in mod.pretty_print()


def test_lowering_is_deterministic_and_each_function_numbers_from_zero():
    body = SAMPLES[0][0]
    a, b = lower(body, SAMPLES[0][1]), lower(body, SAMPLES[0][1], name="g")
    assert a.render()[1:] == b.render()[1:] and shape(a) == shape(b)
    assert shape(a)[0][1] == "t0"


def test_lowering_into_an_existing_builder_continues_its_numbering():
    fn = Function("h", params=[Operand("a", I64)])
    builder = FunctionBuilder(fn)
    builder.block("entry")
    lo = ExprLowerer(builder, {"a": fn.params[0]})
    first = lo.lower(HBinary("add", HVar("a", I64), HLit(1, I64)))
    second = lo.lower(HBinary("mul", HVar("a", I64), HLit(2, I64)))
    assert (first.name, second.name) == ("t1", "t3")          # the builder's counter is shared, never reset


# --- the frontend AST adapter ---------------------------------------------------------------------------------------------------

SPAN = A.Span(0, 1)


def ast_name(ident: str):
    try:
        return A.Name(SPAN, ident)
    except AttributeError:                                    # tolerate an upstream constructor bug in ast_nodes.Name
        n = A.Name.__new__(A.Name)
        n.span, n.ident = SPAN, ident
        return n


def test_ast_expressions_lower_through_the_adapter():
    node = A.Binary(SPAN, ast_name("a"), "+", A.Binary(SPAN, A.Literal(SPAN, 2, "int"), "*", ast_name("b")))
    hir = from_ast(node, {"a": I64, "b": I64})
    assert shape(lower(hir, [("a", I64), ("b", I64)])) == [
        ("const", "t0", ("2",), "i64"), ("mul", "t1", ("%t0", "%b"), "i64"), ("add", "t2", ("%a", "%t1"), "i64"),
        ("ret", None, ("%t2",), None)]


def test_ast_comparison_literals_pipes_and_lists():
    cmp_ = from_ast(A.Binary(SPAN, ast_name("a"), "<=", A.Literal(SPAN, 3, "int")), {"a": I64})
    assert shape(lower(cmp_, [("a", I64)]))[1][:2] == ("le", "t1")
    assert shape(lower(from_ast(A.Literal(SPAN, 1.5, "float"))))[0][2:] == (("1.5",), "f64")
    assert shape(lower(from_ast(A.Literal(SPAN, True, "bool"))))[0][3] == "bool"
    pipe = from_ast(A.Pipe(SPAN, ast_name("x"), ast_name("inc")), {"x": I64}, {"inc": SIG_I_I})
    assert shape(lower(pipe, [("x", I64)]))[0] == ("call", "t0", ("@inc", "%x"), "i64")
    lst = from_ast(A.ListLit(SPAN, [A.Literal(SPAN, 1, "int"), A.Literal(SPAN, 2, "int")]))
    assert lower(lst).ret_type == ArrayType(I64, 2)


def test_ast_adapter_errors():
    for bad, kw in ((ast_name("zzz"), {}), (A.Literal(SPAN, 1, "weird"), {}),
                    (A.Binary(SPAN, A.Literal(SPAN, 1, "int"), "**", A.Literal(SPAN, 2, "int")), {}),
                    (A.Pipe(SPAN, A.Literal(SPAN, 1, "int"), ast_name("nofn")), {"types": {"nofn": I64}}),
                    (A.Return(SPAN, None), {})):
        with pytest.raises(LoweringError):
            from_ast(bad, **kw)
    logical = from_ast(A.Binary(SPAN, A.Literal(SPAN, True, "bool"), "and", A.Literal(SPAN, False, "bool")))
    assert isinstance(logical, HLogical)
    with pytest.raises(LoweringError) as exc:
        lower(logical)
    assert exc.value.code == "L003"


def test_module_self_check_passes():
    from whisper_lang.ir import lower_expr
    assert lower_expr.main() == 0


if __name__ == "__main__":
    # The sealed runner executes a test *file* as `python file.py -v`, which is not pytest; this makes that
    # command run every test above instead of collecting nothing and passing vacuously.
    raise SystemExit(pytest.main([__file__, "-p", "no:cacheprovider", *sys.argv[1:]]))
