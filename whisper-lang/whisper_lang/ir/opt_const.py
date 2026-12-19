"""WHISP-056: constant-folding optimizer for WIR.

Rewrites a module (on a deep copy - the input is never mutated) by
propagating constants through SSA operands within each function and
folding every operation whose inputs are all known constants:

* integer arithmetic (``add/sub/mul/div/rem/shl/shr/xor``) with
  width-accurate two's-complement wrap semantics;
* float arithmetic (``f32`` results rounded through single precision);
* comparisons (``eq/ne/lt/le/gt/ge``) and logical ops;
* ``neg``/``not``, ``cast`` between int widths and int<->float;
* algebraic identities with one constant operand (``x+0``, ``x*1``,
  ``x*0``, ``x/1``, ``x<<0``, ``x>>0``, ``x%1``) - all ops folded here
  are pure, so these preserve observable semantics exactly;
* ``cond_br`` on a constant condition becomes an unconditional ``br``;
* ``phi`` nodes whose incoming values are all the same constant;
* ``str_concat`` of constant strings.

Deliberately NOT folded: division/remainder by zero (the runtime
trap is observable behavior), calls, loads/stores, and anything
whose operands are not provably constant in scope. Propagation is
block-local sequential (SSA definitions dominate their uses and
blocks are emitted in definition order), so no invalid folding can
leak across a branch edge.
"""
from __future__ import annotations

import copy
import struct

from whisper_lang.ir.wir import (
    BoolType,
    Constant,
    FloatType,
    Function,
    FunctionBuilder,
    Instruction,
    IntType,
    Module,
    Operand,
    StringType,
    const_bool,
    const_float,
    const_int,
    const_str,
    const_unit,
)


def _wrap_int(value: int, ty: IntType) -> int:
    mod = 1 << ty.bits
    value %= mod
    if ty.signed and value >= (1 << (ty.bits - 1)):
        value -= mod
    return value


def _round_float(value: float, ty: FloatType) -> float:
    if ty.bits in (16, 32):
        code = "e" if ty.bits == 16 else "f"
        try:
            return struct.unpack("<" + code, struct.pack("<" + code, value))[0]
        except OverflowError:
            return float("inf") if value > 0 else float("-inf")
    return float(value)


def _trunc_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def _fold_binary(op: str, a: Constant, b: Constant, ty) -> Constant | None:
    """Fold one binary op on two constants; None = leave unfolded."""
    if op in ("eq", "ne", "lt", "le", "gt", "ge"):
        if isinstance(a.ty, FloatType) or isinstance(b.ty, FloatType):
            x, y = float(a.value), float(b.value)
        else:
            x, y = a.value, b.value
        return const_bool({"eq": x == y, "ne": x != y, "lt": x < y,
                           "le": x <= y, "gt": x > y, "ge": x >= y}[op])
    if isinstance(ty, IntType):
        x, y = int(a.value), int(b.value)
        if op in ("div", "rem") and y == 0:
            return None  # runtime trap is observable - never fold away
        if op == "add":
            r = x + y
        elif op == "sub":
            r = x - y
        elif op == "mul":
            r = x * y
        elif op == "div":
            r = _trunc_div(x, y)
        elif op == "rem":
            r = x - _trunc_div(x, y) * y
        elif op == "shl":
            r = x << (y & (ty.bits - 1))
        elif op == "shr":
            r = (x >> (y & (ty.bits - 1))) if ty.signed else (x % (1 << ty.bits)) >> (y & (ty.bits - 1))
        elif op == "and":
            r = x & y
        elif op == "or":
            r = x | y
        elif op == "xor":
            r = x ^ y
        elif op in ("eq", "ne", "lt", "le", "gt", "ge"):
            cmp_result = {"eq": x == y, "ne": x != y, "lt": x < y,
                          "le": x <= y, "gt": x > y, "ge": x >= y}[op]
            return const_bool(cmp_result)
        else:
            return None
        return Constant(_wrap_int(r, ty), ty)
    if isinstance(ty, FloatType):
        x, y = float(a.value), float(b.value)
        if op in ("div",) and y == 0.0:
            return None
        if op == "add":
            r = x + y
        elif op == "sub":
            r = x - y
        elif op == "mul":
            r = x * y
        elif op == "div":
            r = x / y
        elif op == "rem":
            import math
            r = math.fmod(x, y) if y != 0.0 else None
            if r is None:
                return None
        elif op in ("eq", "ne", "lt", "le", "gt", "ge"):
            cmp_result = {"eq": x == y, "ne": x != y, "lt": x < y,
                          "le": x <= y, "gt": x > y, "ge": x >= y}[op]
            return const_bool(cmp_result)
        else:
            return None
        return Constant(_round_float(r, ty), ty)
    if isinstance(ty, BoolType):
        x, y = bool(a.value), bool(b.value)
        if op == "and":
            return const_bool(x and y)
        if op == "or":
            return const_bool(x or y)
        if op == "xor":
            return const_bool(x != y)
        if op == "eq":
            return const_bool(x == y)
        if op == "ne":
            return const_bool(x != y)
        return None
    if isinstance(ty, StringType) and op == "str_concat":
        return const_str(str(a.value) + str(b.value))
    return None


def _fold_unary(op: str, a: Constant, ty) -> Constant | None:
    if op == "neg":
        if isinstance(ty, IntType):
            return Constant(_wrap_int(-int(a.value), ty), ty)
        if isinstance(ty, FloatType):
            return Constant(_round_float(-float(a.value), ty), ty)
    if op == "not":
        if isinstance(ty, BoolType):
            return const_bool(not a.value)
        if isinstance(ty, IntType):
            return Constant(_wrap_int(~int(a.value), ty), ty)
    return None


def _fold_cast(src: Constant, dst) -> Constant | None:
    if isinstance(dst, IntType):
        if isinstance(src.ty, FloatType):
            return Constant(_wrap_int(int(float(src.value)), dst), dst)
        if isinstance(src.ty, IntType):
            return Constant(_wrap_int(int(src.value), dst), dst)
        if isinstance(src.ty, BoolType):
            return Constant(_wrap_int(1 if src.value else 0, dst), dst)
    if isinstance(dst, FloatType):
        if isinstance(src.ty, (IntType, FloatType)):
            return Constant(_round_float(float(src.value), dst), dst)
    if isinstance(dst, BoolType) and isinstance(src.ty, IntType):
        return const_bool(int(src.value) != 0)
    return None


def _identity_fold(op: str, args, result_type):
    """One-constant-operand algebraic identities. Returns a replacement
    value (Operand/Constant) or None when no identity applies."""
    if len(args) != 2:
        return None
    a, b = args
    def is_const(v, target):
        return isinstance(v, Constant) and v.value == target
    integer = isinstance(result_type, IntType)
    boolean = isinstance(result_type, BoolType)
    if op == "add" and integer:
        if is_const(b, 0): return a
        if is_const(a, 0): return b
    elif op == "sub" and integer and is_const(b, 0):
        return a
    elif op == "mul" and integer:
        if is_const(b, 1):
            return a
        if isinstance(a, Constant) and a.value == 1:
            return b
        if is_const(b, 0) or is_const(a, 0):
            return const_int(0, result_type.bits, result_type.signed)
    elif op == "div" and integer and is_const(b, 1):
        return a
    elif op == "rem" and integer and is_const(b, 1):
        return const_int(0, result_type.bits, result_type.signed)
    elif op in ("shl", "shr") and integer and is_const(b, 0):
        return a
    elif op == "and" and is_const(b, -1) and integer:
        return a
    elif op == "or" and is_const(b, False if boolean else 0) and (integer or boolean):
        return a
    return None


def fold_constants(module: Module) -> tuple[Module, dict]:
    """Return (folded_copy, stats). The input module is not mutated."""
    folded = Module.from_dict(module.to_dict())
    stats = {"folded": 0, "simplified": 0, "branches_folded": 0}

    for fn in folded.functions.values():
        if fn.is_declaration:
            continue
        for block in fn.blocks:
            env: dict[str, Constant] = {}

            def subst(v):
                if isinstance(v, Operand) and v.name in env:
                    return env[v.name]
                return v

            def rewrite(instr: Instruction) -> Instruction:
                args = tuple(subst(a) for a in instr.args)
                op = instr.op
                ty = instr.ty
                # phi: all incoming same constant -> that constant
                if op == "phi" and instr.result is not None and args:
                    vals = [args[i] for i in range(0, len(args) - 1, 2)]
                    if vals and all(isinstance(v, Constant) for v in vals) \
                            and len({v.value for v in vals}) == 1:
                        env[instr.result.name] = vals[0]
                        stats["folded"] += 1
                        return Instruction(op="const", result=instr.result,
                                           args=(vals[0],), ty=instr.result.ty)
                    return Instruction(op=op, result=instr.result, args=args, ty=ty, attrs=instr.attrs)
                # const materialization registers in env
                if op == "const" and len(args) == 1 and isinstance(args[0], Constant) and instr.result is not None:
                    env[instr.result.name] = args[0]
                    return instr
                # cast
                if op == "cast" and len(args) == 1 and isinstance(args[0], Constant) and ty is not None:
                    folded_const = _fold_cast(args[0], ty)
                    if folded_const is not None and instr.result is not None:
                        env[instr.result.name] = folded_const
                        stats["folded"] += 1
                        return Instruction(op="const", result=instr.result,
                                           args=(folded_const,), ty=ty, attrs=instr.attrs)
                    return Instruction(op=op, result=instr.result, args=args, ty=ty, attrs=instr.attrs)
                # unary
                if op in ("neg", "not") and len(args) == 1 and isinstance(args[0], Constant) and ty is not None:
                    folded_const = _fold_unary(op, args[0], ty)
                    if folded_const is not None and instr.result is not None:
                        env[instr.result.name] = folded_const
                        stats["folded"] += 1
                        return Instruction(op="const", result=instr.result,
                                           args=(folded_const,), ty=ty, attrs=instr.attrs)
                    return Instruction(op=op, result=instr.result, args=args, ty=ty, attrs=instr.attrs)
                # binary folding / identities
                if op in ("add", "sub", "mul", "div", "rem", "shl", "shr", "and", "or", "xor",
                          "eq", "ne", "lt", "le", "gt", "ge", "str_concat") \
                        and len(args) == 2 and ty is not None and instr.result is not None:
                    if isinstance(args[0], Constant) and isinstance(args[1], Constant):
                        folded_const = _fold_binary(op, args[0], args[1], ty)
                        if folded_const is not None:
                            env[instr.result.name] = folded_const
                            stats["folded"] += 1
                            return Instruction(op="const", result=instr.result,
                                               args=(folded_const,), ty=ty, attrs=instr.attrs)
                    else:
                        ident = _identity_fold(op, args, ty)
                        if ident is not None:
                            stats["simplified"] += 1
                            if isinstance(ident, Constant):
                                env[instr.result.name] = ident
                                return Instruction(op="const", result=instr.result,
                                                   args=(ident,), ty=ty, attrs=instr.attrs)
                            # Pure copy of the surviving operand: keep an
                            # explicit `move` so SSA names stay defined.
                            return Instruction(op="move", result=instr.result,
                                               args=(ident,), ty=ty, attrs=instr.attrs)
                    return Instruction(op=op, result=instr.result, args=args, ty=ty, attrs=instr.attrs)
                return Instruction(op=op, result=instr.result, args=args, ty=ty, attrs=instr.attrs)

            block.instructions = [rewrite(i) for i in block.instructions]
            if block.terminator is not None:
                term = block.terminator
                new_args = tuple(subst(a) for a in term.args)
                if term.op == "cond_br" and len(new_args) == 3 and isinstance(new_args[0], Constant):
                    taken = new_args[1] if new_args[0].value else new_args[2]
                    block.terminator = Instruction(op="br", result=None, args=(taken,))
                    stats["branches_folded"] += 1
                else:
                    block.terminator = Instruction(op=term.op, result=term.result,
                                                   args=new_args, ty=term.ty, attrs=term.attrs)
    stats["total_rewrites"] = stats["folded"] + stats["simplified"] + stats["branches_folded"]
    return folded, stats


def main() -> None:
    """Executable smoke check for the constant-folding deliverable."""
    ty = IntType(64, True)
    module = Module(name="opt_const_smoke")
    function = Function(name="answer", params=[], ret_type=ty)
    builder = FunctionBuilder(function)
    builder.block("entry")
    total = builder.emit("add", const_int(20), const_int(22), result_type=ty, name="total")
    builder.ret(total)
    module.add_function(function)
    folded, stats = fold_constants(module)
    original_op = module.function("answer").blocks[0].instructions[0].op
    folded_instr = folded.function("answer").blocks[0].instructions[0]
    if original_op != "add" or folded_instr.op != "const" \
            or not isinstance(folded_instr.args[0], Constant) \
            or folded_instr.args[0].value != 42 or stats["folded"] != 1:
        raise SystemExit("constant-folding smoke failed")
    print("WHISP056_OPT_CONST_OK: 20 + 22 folded to 42; input preserved")


if __name__ == "__main__":
    main()


__all__ = ["fold_constants"]
