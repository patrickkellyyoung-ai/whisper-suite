# WHISP-056: constant-folding optimizer tests.
#
# Acceptance: identical outputs pre- and post-fold. A small WIR
# interpreter (test-only) executes modules before and after folding
# and compares results across inputs; structural assertions prove the
# folds actually happened (const instructions, branch folding,
# div-by-zero preservation) and the input module is never mutated.
#
# Run: python tests/test_whisp_056_opt_const.py
from __future__ import annotations

import sys
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ir.opt_const import fold_constants  # noqa: E402
from whisper_lang.ir.wir import (  # noqa: E402
    BoolType,
    Constant,
    FloatType,
    Function,
    FunctionBuilder,
    IntType,
    Module,
    Operand,
    StringType,
    const_bool,
    const_float,
    const_int,
    const_str,
)

I64 = IntType(64, True)
F64 = FloatType(64)


# --------------------------------------------------------------------------
# Tiny WIR interpreter (test harness only)
# --------------------------------------------------------------------------
def wrap(v, ty):
    if isinstance(ty, IntType):
        mod = 1 << ty.bits
        v %= mod
        if ty.signed and v >= (1 << (ty.bits - 1)):
            v -= mod
    return v


def run_module(module: Module, fn_name: str, args: dict) -> object:
    fn = module.function(fn_name)
    env = {p.name: args[p.name] for p in fn.params}
    labels = {b.label: b for b in fn.blocks}
    block = fn.entry
    prev = None
    steps = 0
    while True:
        steps += 1
        assert steps < 10000, "interpreter loop bound"
        for instr in block.instructions:
            if instr.op == "phi":
                chosen = None
                for i in range(0, len(instr.args) - 1, 2):
                    if instr.args[i + 1] == prev:
                        src = instr.args[i]
                        chosen = env[src.name] if isinstance(src, Operand) else src.value
                env[instr.result.name] = chosen
                continue
            vals = [env[a.name] if isinstance(a, Operand) else a.value if isinstance(a, Constant) else a
                    for a in instr.args]
            result = _eval_op(instr.op, vals, instr)
            if instr.result is not None:
                env[instr.result.name] = result
        term = block.terminator
        assert term is not None, f"block {block.label} has no terminator"
        tvals = [env[a.name] if isinstance(a, Operand) else a.value if isinstance(a, Constant) else a
                 for a in term.args]
        if term.op == "ret":
            return tvals[0] if tvals else None
        if term.op == "br":
            prev, block = block.label, labels[tvals[0]]
        elif term.op == "cond_br":
            prev, block = block.label, labels[tvals[1] if tvals[0] else tvals[2]]
        else:
            raise AssertionError(f"unsupported terminator {term.op}")


def _eval_op(op, vals, instr):
    ty = instr.ty
    if op == "const":
        return vals[0]
    if op == "move":
        return vals[0]
    if op == "neg":
        return wrap(-vals[0], ty) if isinstance(ty, IntType) else -vals[0]
    if op == "not":
        return (not vals[0]) if isinstance(ty, BoolType) else wrap(~vals[0], ty)
    if op == "cast":
        dst = ty
        if isinstance(dst, IntType):
            return wrap(int(vals[0]), dst)
        if isinstance(dst, FloatType):
            return float(vals[0])
        return vals[0]
    if op == "str_concat":
        return str(vals[0]) + str(vals[1])
    a, b = vals
    if op == "add": return wrap(a + b, ty) if isinstance(ty, IntType) else a + b
    if op == "sub": return wrap(a - b, ty) if isinstance(ty, IntType) else a - b
    if op == "mul": return wrap(a * b, ty) if isinstance(ty, IntType) else a * b
    if op == "div":
        q = abs(a) // abs(b)
        return wrap(-q if (a < 0) != (b < 0) else q, ty)
    if op == "rem":
        q = abs(a) // abs(b)
        q = -q if (a < 0) != (b < 0) else q
        return wrap(a - q * b, ty)
    if op == "shl": return wrap(a << (b & 63), ty)
    if op == "shr": return wrap(a >> (b & 63), ty)
    if op == "and": return (a and b) if isinstance(ty, BoolType) else wrap(a & b, ty)
    if op == "or": return (a or b) if isinstance(ty, BoolType) else wrap(a | b, ty)
    if op == "xor": return (a != b) if isinstance(ty, BoolType) else wrap(a ^ b, ty)
    if op == "eq": return a == b
    if op == "ne": return a != b
    if op == "lt": return a < b
    if op == "le": return a <= b
    if op == "gt": return a > b
    if op == "ge": return a >= b
    raise AssertionError(f"interpreter does not support {op}")


def ops_in(fn):
    out = []
    for b in fn.blocks:
        out.extend(i.op for i in b.instructions)
    return out


# --------------------------------------------------------------------------
def build_poly_module() -> Module:
    m = Module(name="poly")
    fn = Function(name="poly", params=[Operand("x", I64)], ret_type=I64)
    b = FunctionBuilder(fn)
    b.block("entry")
    a = b.emit("const", const_int(2), result_type=I64, name="a")
    c = b.emit("add", a, const_int(3), result_type=I64, name="c")       # 5
    d = b.emit("mul", c, const_int(4), result_type=I64, name="d")       # 20
    e = b.emit("sub", d, const_int(5), result_type=I64, name="e")       # 15
    f = b.emit("add", e, Operand("x", I64), result_type=I64, name="f")
    b.ret(f)
    m.add_function(fn)
    return m


def build_branchy_module() -> Module:
    m = Module(name="branchy")
    fn = Function(name="classify", params=[Operand("x", I64)], ret_type=I64)
    b = FunctionBuilder(fn)
    b.block("entry")
    big = b.emit("gt", Operand("x", I64), const_int(100), result_type=BoolType(), name="big")
    b.terminator("cond_br", big, "big_block", "small_block")
    b.block("small_block")
    small = b.emit("mul", Operand("x", I64), const_int(2), result_type=I64, name="small_v")
    b.terminator("br", "merge")
    b.block("big_block")
    bigv = b.emit("add", Operand("x", I64), const_int(1000), result_type=I64, name="big_v")
    b.terminator("br", "merge")
    b.block("merge")
    phi = b.emit("phi", small, "small_block", bigv, "big_block", result_type=I64, name="r")
    b.ret(phi)
    m.add_function(fn)

    # Constant-condition function: cond_br on `true` folds to br.
    g = Function(name="always", params=[], ret_type=I64)
    b2 = FunctionBuilder(g)
    b2.block("entry")
    b2.terminator("cond_br", const_bool(True), "yes", "no")
    b2.block("yes")
    b2.ret(const_int(1))
    b2.block("no")
    b2.ret(const_int(2))
    m.add_function(g)
    return m


# --------------------------------------------------------------------------
def test_constant_chain_folds_and_matches():
    module = build_poly_module()
    before = module.pretty_print()
    folded, stats = fold_constants(module)
    assert module.pretty_print() == before, "input module mutated by folding"

    fn = folded.function("poly")
    ops = ops_in(fn)
    assert ops.count("const") >= 3 and "add" in ops and "mul" not in ops, ops
    # The three pure-constant ops became const; the x-dependent add remains.
    remaining_nonconst = [i for b in fn.blocks for i in b.instructions
                          if i.op in ("add", "mul", "sub")]
    assert len(remaining_nonconst) == 1 and remaining_nonconst[0].op == "add", ops
    assert stats["folded"] >= 3, stats

    for x in (-10, 0, 7, 10**12):
        assert run_module(module, "poly", {"x": x}) == run_module(folded, "poly", {"x": x}) == 15 + x


def test_identities_and_div_zero_preserved():
    m = Module(name="ids")
    fn = Function(name="f", params=[Operand("x", I64)], ret_type=I64)
    b = FunctionBuilder(fn)
    b.block("entry")
    t1 = b.emit("mul", Operand("x", I64), const_int(1), result_type=I64, name="t1")
    t2 = b.emit("mul", Operand("x", I64), const_int(0), result_type=I64, name="t2")
    t3 = b.emit("add", t1, t2, result_type=I64, name="t3")
    b.ret(t3)
    m.add_function(fn)

    folded, stats = fold_constants(m)
    f2 = folded.function("f")
    assert stats["simplified"] >= 2, stats
    for x in (-3, 0, 42):
        assert run_module(m, "f", {"x": x}) == run_module(folded, "f", {"x": x}) == x

    # Division by zero is observable behavior: never folded away.
    m2 = Module(name="div0")
    g = Function(name="g", params=[], ret_type=I64)
    b2 = FunctionBuilder(g)
    b2.block("entry")
    q = b2.emit("div", const_int(10), const_int(0), result_type=I64, name="q")
    b2.ret(q)
    m2.add_function(g)
    folded2, _ = fold_constants(m2)
    assert "div" in ops_in(folded2.function("g")), folded2.pretty_print()


def test_branch_folding_and_phi_semantics():
    module = build_branchy_module()
    folded, stats = fold_constants(module)
    assert stats["branches_folded"] >= 1

    always = folded.function("always")
    entry = always.block("entry")
    assert entry.terminator.op == "br" and entry.terminator.args == ("yes",), entry.terminator.render()
    assert run_module(module, "always", {}) == run_module(folded, "always", {}) == 1

    for x in (-5, 0, 100, 101, 10**6):
        assert run_module(module, "classify", {"x": x}) == \
            run_module(folded, "classify", {"x": x}) == (2 * x if x <= 100 else x + 1000)


def test_float_cast_and_string_folds():
    m = Module(name="misc")
    fn = Function(name="mix", params=[Operand("x", I64)], ret_type=F64)
    b = FunctionBuilder(fn)
    b.block("entry")
    p = b.emit("mul", const_float(1.5), const_float(2.0), result_type=F64, name="p")  # 3.0
    q = b.emit("cast", const_int(7), result_type=F64, name="q")                        # 7.0
    s = b.emit("add", p, q, result_type=F64, name="s")                                 # 10.0
    xf = b.emit("cast", Operand("x", I64), result_type=F64, name="xf")
    total = b.emit("add", s, xf, result_type=F64, name="total")
    b.ret(total)
    m.add_function(fn)

    g = Function(name="greet", params=[], ret_type=StringType())
    b2 = FunctionBuilder(g)
    b2.block("entry")
    msg = b2.emit("str_concat", const_str("hel"), const_str("lo"), result_type=StringType(), name="msg")
    b2.ret(msg)
    m.add_function(g)

    folded, stats = fold_constants(m)
    assert run_module(m, "mix", {"x": 3}) == run_module(folded, "mix", {"x": 3}) == 13.0
    assert run_module(folded, "greet", {}) == "hello"
    assert stats["folded"] >= 3, stats
    assert "mul" not in ops_in(folded.function("mix"))


def test_comparison_result_type_and_float_identity_semantics():
    m = Module(name="comparison")
    fn = Function(name="less", params=[], ret_type=BoolType())
    b = FunctionBuilder(fn)
    b.block("entry")
    cmp = b.emit("lt", const_int(2), const_int(3), result_type=BoolType(), name="cmp")
    b.ret(cmp)
    m.add_function(fn)
    folded, _ = fold_constants(m)
    assert run_module(m, "less", {}) is True
    assert run_module(folded, "less", {}) is True

    f = Function(name="times_zero", params=[Operand("x", F64)], ret_type=F64)
    fb = FunctionBuilder(f)
    fb.block("entry")
    product = fb.emit("mul", Operand("x", F64), const_float(0.0), result_type=F64, name="p")
    fb.ret(product)
    fm = Module(name="float_identity")
    fm.add_function(f)
    ff, stats = fold_constants(fm)
    before_nan = run_module(fm, "times_zero", {"x": float("nan")})
    after_nan = run_module(ff, "times_zero", {"x": float("nan")})
    assert math.isnan(before_nan) and math.isnan(after_nan)
    before_zero = run_module(fm, "times_zero", {"x": -0.0})
    after_zero = run_module(ff, "times_zero", {"x": -0.0})
    assert math.copysign(1.0, before_zero) == math.copysign(1.0, after_zero) == -1.0
    assert stats["simplified"] == 0


def test_no_fold_needed_module_unchanged_semantics():
    m = Module(name="plain")
    fn = Function(name="inc", params=[Operand("x", I64)], ret_type=I64)
    b = FunctionBuilder(fn)
    b.block("entry")
    r = b.emit("add", Operand("x", I64), Operand("x", I64), result_type=I64, name="r")
    b.ret(r)
    m.add_function(fn)
    folded, stats = fold_constants(m)
    assert stats["total_rewrites"] == 0, stats
    assert folded.pretty_print() == m.pretty_print()
    assert run_module(folded, "inc", {"x": 21}) == 42


test_constant_chain_folds_and_matches()
test_identities_and_div_zero_preserved()
test_branch_folding_and_phi_semantics()
test_float_cast_and_string_folds()
test_comparison_result_type_and_float_identity_semantics()
test_no_fold_needed_module_unchanged_semantics()

print("WHISP-056 PASS: constant folding preserves observable semantics (interpreter-verified pre/post, div-by-zero kept)")
print("WHISP056_OPT_CONST_OK")
