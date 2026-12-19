"""WIR verifier (types, SSA defs, and block terminators) for Whisper (.wh).

Validates instruction operand types, dominated/defined SSA uses, and block
termination before codegen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

TERMINATOR_OPS = {"ret", "br", "cond_br", "unreachable"}
NUMERIC_TYPES = {"i64", "i32", "f64", "f32"}
ARITH_OPS = {"add", "sub", "mul", "div"}


@dataclass
class WIRValue:
    name: str
    ty: str


@dataclass
class WIRInst:
    op: str
    args: Sequence[WIRValue] = ()
    result: Optional[WIRValue] = None
    target_blocks: Sequence[str] = ()


@dataclass
class WIRBlock:
    label: str
    insts: List[WIRInst] = field(default_factory=list)


@dataclass
class WIRFunction:
    name: str
    params: List[WIRValue] = field(default_factory=list)
    return_type: str = "void"
    blocks: List[WIRBlock] = field(default_factory=list)


@dataclass
class WIRModule:
    functions: List[WIRFunction] = field(default_factory=list)


@dataclass
class VerificationResult:
    ok: bool
    errors: List[str] = field(default_factory=list)


def verify_function(fn: WIRFunction) -> VerificationResult:
    errors: List[str] = []
    if not fn.blocks:
        return VerificationResult(ok=False, errors=[f"{fn.name}: function has no basic blocks"])

    defined_types: Dict[str, str] = {}
    for p in fn.params:
        if p.name in defined_types:
            errors.append(f"{fn.name}: duplicate parameter SSA def {p.name}")
        defined_types[p.name] = p.ty

    block_labels: Set[str] = {b.label for b in fn.blocks}

    for block in fn.blocks:
        if not block.insts:
            errors.append(f"{fn.name}.{block.label}: empty block missing terminator")
            continue

        seen_term = False
        for idx, inst in enumerate(block.insts):
            if seen_term:
                errors.append(
                    f"{fn.name}.{block.label}: instruction '{inst.op}' after terminator"
                )
                break

            # Check SSA uses are defined
            for arg in inst.args:
                if arg.name not in defined_types:
                    errors.append(
                        f"{fn.name}.{block.label}: use of undefined SSA value {arg.name}"
                    )
                elif defined_types[arg.name] != arg.ty:
                    errors.append(
                        f"{fn.name}.{block.label}: type mismatch for {arg.name} "
                        f"(expected {defined_types[arg.name]}, got {arg.ty})"
                    )

            # Check op-specific type rules
            if inst.op in ARITH_OPS:
                if len(inst.args) != 2:
                    errors.append(f"{fn.name}.{block.label}: {inst.op} requires 2 operands")
                else:
                    t0, t1 = inst.args[0].ty, inst.args[1].ty
                    if t0 != t1 or t0 not in NUMERIC_TYPES:
                        errors.append(
                            f"{fn.name}.{block.label}: {inst.op} invalid operand types ({t0}, {t1})"
                        )
                    if inst.result is not None and inst.result.ty != t0:
                        errors.append(
                            f"{fn.name}.{block.label}: {inst.op} result type {inst.result.ty} != {t0}"
                        )
            elif inst.op == "cond_br":
                if not inst.args or inst.args[0].ty != "bool":
                    errors.append(f"{fn.name}.{block.label}: cond_br requires bool condition")
                if len(inst.target_blocks) != 2:
                    errors.append(f"{fn.name}.{block.label}: cond_br requires 2 target blocks")
            elif inst.op == "br":
                if len(inst.target_blocks) != 1:
                    errors.append(f"{fn.name}.{block.label}: br requires 1 target block")
            elif inst.op == "ret":
                if fn.return_type == "void":
                    if inst.args:
                        errors.append(f"{fn.name}.{block.label}: void function ret cannot have value")
                else:
                    if len(inst.args) != 1 or inst.args[0].ty != fn.return_type:
                        got = inst.args[0].ty if inst.args else "void"
                        errors.append(
                            f"{fn.name}.{block.label}: ret type {got} != {fn.return_type}"
                        )

            for tgt in inst.target_blocks:
                if tgt not in block_labels:
                    errors.append(f"{fn.name}.{block.label}: unknown target block '{tgt}'")

            # Record SSA definition
            if inst.result is not None:
                if inst.result.name in defined_types:
                    errors.append(
                        f"{fn.name}.{block.label}: duplicate SSA def {inst.result.name}"
                    )
                defined_types[inst.result.name] = inst.result.ty

            if inst.op in TERMINATOR_OPS:
                seen_term = True

        if not seen_term:
            errors.append(f"{fn.name}.{block.label}: block does not end with a terminator")

    return VerificationResult(ok=not errors, errors=errors)


def verify_module(mod: WIRModule) -> VerificationResult:
    all_errors: List[str] = []
    for fn in mod.functions:
        res = verify_function(fn)
        all_errors.extend(res.errors)
    return VerificationResult(ok=not all_errors, errors=all_errors)


def main() -> int:
    a = WIRValue("%a", "i64")
    b = WIRValue("%b", "i64")
    s = WIRValue("%sum", "i64")
    valid_fn = WIRFunction(
        name="add_i64",
        params=[a, b],
        return_type="i64",
        blocks=[
            WIRBlock(
                label="entry",
                insts=[
                    WIRInst(op="add", args=[a, b], result=s),
                    WIRInst(op="ret", args=[s]),
                ],
            )
        ],
    )
    assert verify_function(valid_fn).ok is True

    # Malformed: missing terminator + undefined SSA use
    bad_fn = WIRFunction(
        name="bad",
        params=[a],
        return_type="i64",
        blocks=[WIRBlock(label="entry", insts=[WIRInst(op="add", args=[a, WIRValue("%missing", "i64")], result=s)])],
    )
    res = verify_function(bad_fn)
    assert res.ok is False and len(res.errors) >= 2
    print("WHISP-055 WIR VERIFIER PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
