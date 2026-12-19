"""WHISP-647 acceptance: constant propagation & LICM in WIR (opt_v2).

Run: python tests/v10/test_whisp_647_opt_v2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ir.opt_v2 import dominators, licm, optimize, propagate_constants  # noqa: E402
from whisper_lang.ir.wir import (  # noqa: E402
    BoolType, Constant, Function, FunctionBuilder, IntType, Module, Operand,
    const_int,
)

I64 = IntType(64, True)


# --------------------------------------------------------------------------
# tiny WIR interpreter (adapted from the WHISP-056 harness pattern)
# --------------------------------------------------------------------------
def _ev(op, vals):
    if op == "const":
        return vals[0]
    if op == "move":
        return vals[0]
    if op == "add":
        return vals[0] + vals[1]
    if op == "sub":
        return vals[0] - vals[1]
    if op == "mul":
        return vals[0] * vals[1]
    if op == "lt":
        return vals[0] < vals[1]
    if op == "le":
        return vals[0] <= vals[1]
    if op == "eq":
        return vals[0] == vals[1]
    raise AssertionError(f"unsupported op in interpreter: {op}")


def run_module(module, fn_name, args):
    fn = module.function(fn_name)
    env = {p.name: args[p.name] for p in fn.params}
    labels = {b.label: b for b in fn.blocks}
    block, prev, steps = fn.entry, None, 0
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
            vals = [env[a.name] if isinstance(a, Operand) else a.value
                    if hasattr(a, "value") else a for a in instr.args]
            out = _ev(instr.op, vals)
            if instr.result is not None:
                env[instr.result.name] = out
        term = block.terminator
        tvals = [env[a.name] if isinstance(a, Operand) else a.value
                 if hasattr(a, "value") else a for a in term.args]
        if term.op == "ret":
            return tvals[0] if tvals else None
        if term.op == "br":
            prev, block = block.label, labels[tvals[0]]
        elif term.op == "cond_br":
            prev, block = block.label, labels[tvals[1] if tvals[0] else tvals[2]]
        else:
            raise AssertionError(f"unsupported terminator {term.op}")


def module_of(fn):
    m = Module(fn.name)
    m.add_function(fn)
    return m


def loop_module():
    """for i in 0..n: s += (n*3 + 1)   -- the add/mul are loop-invariant."""
    fn = Function("sumloop", params=[Operand("n", I64)], ret_type=I64)
    b = FunctionBuilder(fn)
    entry = b.block("entry")
    i0 = b.emit("const", const_int(0), result_type=I64, name="i0")
    s0 = b.emit("const", const_int(0), result_type=I64, name="s0")
    b.br("header")
    header = b.block("header")
    iv = b.emit("phi", i0, "entry", Operand("inext", I64), "body",
                result_type=I64, name="i")
    sv = b.emit("phi", s0, "entry", Operand("snext", I64), "body",
                result_type=I64, name="s")
    cond = b.emit("lt", iv, Operand("n", I64), result_type=BoolType(), name="cond")
    b.cond_br(cond, "body", "exit")
    body = b.block("body")
    t = b.emit("mul", Operand("n", I64), const_int(3), result_type=I64, name="t")
    u = b.emit("add", t, const_int(1), result_type=I64, name="u")
    snext = b.emit("add", sv, u, result_type=I64, name="snext")
    b.emit("add", iv, const_int(1), result_type=I64, name="inext")
    b.br("header")
    exitb = b.block("exit")
    b.ret(sv)
    return module_of(fn)


def test_loop_execution_equivalence():
    m = loop_module()
    opt, stats = optimize(m)
    for n in (0, 1, 5, 10):
        before = run_module(m, "sumloop", {"n": n})
        after = run_module(opt, "sumloop", {"n": n})
        assert before == after == n * (3 * n + 1), (n, before, after)
    assert stats["hoisted"] >= 2, stats
    assert stats["loops"] >= 1 and stats["preheaders_created"] >= 1


def test_licm_structure_preheader():
    m = loop_module()
    out, stats = licm(m)
    fn = out.function("sumloop")
    labels = [b.label for b in fn.blocks]
    pre_idx = labels.index("header.preheader")
    assert labels[pre_idx + 1] == "header"
    pre = fn.block("header.preheader")
    moved_ops = [i.op for i in pre.instructions]
    assert "mul" in moved_ops and "add" in moved_ops, moved_ops
    body = fn.block("body")
    assert all(i.op != "mul" for i in body.instructions)
    # entry no longer branches directly to header; phi updated to preheader
    entry = fn.block("entry")
    assert entry.terminator.args == ("header.preheader",)
    header = fn.block("header")
    phi_args = header.instructions[0].args
    assert phi_args[1] == "header.preheader", phi_args
    assert stats["hoisted"] >= 2


def test_licm_skips_loop_variant_and_calls():
    m = loop_module()
    out, _ = licm(m)
    body = out.function("sumloop").block("body")
    ops = [i.op for i in body.instructions]
    assert ops.count("add") >= 1  # snext/inext (loop-variant) stay


def test_propagate_across_dominating_block():
    fn = Function("f", params=[Operand("x", I64)], ret_type=I64)
    b = FunctionBuilder(fn)
    b.block("entry")
    c = b.emit("const", const_int(7), result_type=I64, name="c")
    cond = b.emit("lt", Operand("x", I64), const_int(10), result_type=BoolType(), name="cond")
    b.cond_br(cond, "then", "else")
    b.block("then")
    b.emit("add", c, Operand("x", I64), result_type=I64, name="t1")
    b.br("join")
    b.block("else")
    b.emit("mul", c, const_int(2), result_type=I64, name="e1")
    b.br("join")
    joined = b.block("join")
    # phi joins t1/e1
    b.emit("phi", Operand("t1", I64), "then", Operand("e1", I64), "else",
           result_type=I64, name="r")
    b.ret(Operand("r", I64))
    m = module_of(fn)
    out, stats = propagate_constants(m)
    assert stats["substituted"] >= 2, stats
    then_block = out.function("f").block("then")
    assert any(isinstance(a, Constant)
               for ins in then_block.instructions for a in ins.args)


def test_copy_propagation_chain():
    fn = Function("g", params=[Operand("x", I64)], ret_type=I64)
    b = FunctionBuilder(fn)
    b.block("entry")
    c = b.emit("const", const_int(5), result_type=I64, name="c")
    m1 = b.emit("move", c, result_type=I64, name="m1")
    m2 = b.emit("move", m1, result_type=I64, name="m2")
    r = b.emit("add", m2, Operand("x", I64), result_type=I64, name="r")
    b.ret(r)
    m = module_of(fn)
    out, stats = propagate_constants(m)
    assert stats["copies_resolved"] >= 2, stats
    add_instr = [i for i in out.function("g").block("entry").instructions if i.op == "add"][0]
    assert getattr(add_instr.args[0], "value", None) == 5


def test_non_dominated_use_not_substituted():
    # const defined only in `then` must not leak into `else`.
    fn = Function("h", params=[Operand("x", I64)], ret_type=I64)
    b = FunctionBuilder(fn)
    b.block("entry")
    cond = b.emit("lt", Operand("x", I64), const_int(10), result_type=BoolType(), name="cond")
    b.cond_br(cond, "then", "else")
    b.block("then")
    c = b.emit("const", const_int(9), result_type=I64, name="c")
    b.emit("add", c, Operand("x", I64), result_type=I64, name="t1")
    b.br("join")
    b.block("else")
    # illegal-ish reuse of %c here (does not dominate) - optimizer must not fold it in
    b.emit("add", Operand("c", I64), Operand("x", I64), result_type=I64, name="e1")
    b.br("join")
    b.block("join")
    b.emit("phi", Operand("t1", I64), "then", Operand("e1", I64), "else",
           result_type=I64, name="r")
    b.ret(Operand("r", I64))
    m = module_of(fn)
    out, stats = propagate_constants(m)
    else_block = out.function("h").block("else")
    add_instr = [i for i in else_block.instructions if i.op == "add"][0]
    assert isinstance(add_instr.args[0], Operand), add_instr.args


def test_input_not_mutated_and_dominators():
    m = loop_module()
    snapshot = m.to_dict()
    optimize(m)
    assert m.to_dict() == snapshot
    fn = m.function("sumloop")
    dom = dominators(fn)
    assert dom["entry"] == {"entry"}
    assert {"entry", "header"} <= dom["body"]
    assert "body" not in dom["header"]


def test_optimize_stats_and_straightline():
    fn = Function("k", params=[Operand("x", I64)], ret_type=I64)
    b = FunctionBuilder(fn)
    b.block("entry")
    c = b.emit("const", const_int(4), result_type=I64, name="c")
    r = b.emit("mul", c, c, result_type=I64, name="r")
    b.ret(r)
    m = module_of(fn)
    opt, stats = optimize(m)
    assert run_module(opt, "k", {"x": 123}) == 16
    assert stats.get("folded", 0) >= 1


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-647 PASS: opt_v2 ({len(tests)} tests) - const/copy propagation + LICM")
    print("WHISP647_OPT_V2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
