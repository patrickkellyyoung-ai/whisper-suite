"""HIR-to-WIR function & module lowering for Whisper (.wh)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class WIRInstr:
    op: str
    args: Tuple[Any, ...] = ()


@dataclass(frozen=True)
class WIRFunction:
    name: str
    params: List[str]
    instrs: List[WIRInstr] = field(default_factory=list)


@dataclass(frozen=True)
class WIRModule:
    name: str
    functions: Dict[str, WIRFunction] = field(default_factory=dict)


@dataclass(frozen=True)
class HIRFunction:
    name: str
    params: List[str]
    ops: List[Tuple[str, Tuple[Any, ...]]] = field(default_factory=list)


@dataclass(frozen=True)
class HIRModule:
    name: str
    functions: List[HIRFunction] = field(default_factory=list)


def lower_function(fn: HIRFunction, known_fns: set[str]) -> WIRFunction:
    instrs: List[WIRInstr] = []
    for op, args in fn.ops:
        if op == "call":
            target = args[0]
            if target not in known_fns:
                raise ValueError(f"Unresolved call target '{target}' in function '{fn.name}'")
            instrs.append(WIRInstr("CALL", args))
        elif op == "const":
            instrs.append(WIRInstr("LOAD_CONST", args))
        elif op == "var":
            instrs.append(WIRInstr("LOAD_VAR", args))
        elif op == "add":
            instrs.append(WIRInstr("ADD", args))
        elif op == "ret":
            instrs.append(WIRInstr("RET", args))
        else:
            instrs.append(WIRInstr(op.upper(), args))
    if not instrs or instrs[-1].op != "RET":
        instrs.append(WIRInstr("RET", ()))
    return WIRFunction(name=fn.name, params=list(fn.params), instrs=instrs)


def lower_module(hir: HIRModule) -> WIRModule:
    """Lower a complete multi-function HIRModule into a verified WIRModule."""
    known_fns = {fn.name for fn in hir.functions}
    wir_fns: Dict[str, WIRFunction] = {}
    for fn in hir.functions:
        wir_fns[fn.name] = lower_function(fn, known_fns)
    return WIRModule(name=hir.name, functions=wir_fns)
