"""WIR optimizer: dead-code elimination & basic inlining for Whisper (.wh).

Eliminates unreachable blocks and unused pure ops, preserves side effects,
and safely inlines small pure functions.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Set

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.ir.verifier import (
    TERMINATOR_OPS,
    WIRBlock,
    WIRFunction,
    WIRInst,
    WIRModule,
    WIRValue,
)

SIDE_EFFECT_OPS = TERMINATOR_OPS | {"call", "store", "print", "io_write"}


def eliminate_unreachable_blocks(fn: WIRFunction) -> WIRFunction:
    """Remove basic blocks not reachable from the entry block."""
    if not fn.blocks:
        return fn
    block_map = {b.label: b for b in fn.blocks}
    visited: Set[str] = set()
    q: deque[str] = deque([fn.blocks[0].label])
    while q:
        lbl = q.popleft()
        if lbl in visited or lbl not in block_map:
            continue
        visited.add(lbl)
        for inst in block_map[lbl].insts:
            for tgt in inst.target_blocks:
                if tgt not in visited:
                    q.append(tgt)
    fn.blocks = [b for b in fn.blocks if b.label in visited]
    return fn


def eliminate_dead_code(fn: WIRFunction) -> WIRFunction:
    """Iteratively remove pure instructions whose results are never used."""
    changed = True
    while changed:
        changed = False
        used: Set[str] = set()
        for block in fn.blocks:
            for inst in block.insts:
                for arg in inst.args:
                    used.add(arg.name)

        for block in fn.blocks:
            kept: List[WIRInst] = []
            for inst in block.insts:
                is_pure = inst.op not in SIDE_EFFECT_OPS
                if is_pure and inst.result is not None and inst.result.name not in used:
                    changed = True
                    continue
                kept.append(inst)
            block.insts = kept
    return fn


def _is_small_pure_callee(fn: WIRFunction, max_insts: int) -> bool:
    if len(fn.blocks) != 1:
        return False
    insts = fn.blocks[0].insts
    if len(insts) > max_insts or not insts or insts[-1].op != "ret":
        return False
    for inst in insts[:-1]:
        if inst.op in SIDE_EFFECT_OPS:
            return False
    return True


def inline_small_pure_functions(mod: WIRModule, max_insts: int = 4) -> WIRModule:
    """Inline single-block small pure functions into callers."""
    fn_map: Dict[str, WIRFunction] = {f.name: f for f in mod.functions}
    inline_counter = 0

    for caller in mod.functions:
        for block in caller.blocks:
            new_insts: List[WIRInst] = []
            for inst in block.insts:
                if inst.op == "call" and inst.target_blocks:
                    callee_name = inst.target_blocks[0]
                    callee = fn_map.get(callee_name)
                    if (
                        callee is not None
                        and callee is not caller
                        and _is_small_pure_callee(callee, max_insts)
                        and len(inst.args) == len(callee.params)
                    ):
                        inline_counter += 1
                        prefix = f"%inl{inline_counter}_"
                        subst: Dict[str, WIRValue] = {
                            p.name: arg for p, arg in zip(callee.params, inst.args)
                        }
                        for c_inst in callee.blocks[0].insts:
                            if c_inst.op == "ret":
                                if inst.result is not None and c_inst.args:
                                    ret_val = subst.get(c_inst.args[0].name, c_inst.args[0])
                                    new_insts.append(
                                        WIRInst(op="mov", args=[ret_val], result=inst.result)
                                    )
                            else:
                                mapped_args = [subst.get(a.name, a) for a in c_inst.args]
                                mapped_res = None
                                if c_inst.result is not None:
                                    new_name = prefix + c_inst.result.name.lstrip("%")
                                    mapped_res = WIRValue(new_name, c_inst.result.ty)
                                    subst[c_inst.result.name] = mapped_res
                                new_insts.append(
                                    WIRInst(
                                        op=c_inst.op,
                                        args=mapped_args,
                                        result=mapped_res,
                                        target_blocks=c_inst.target_blocks,
                                    )
                                )
                        continue
                new_insts.append(inst)
            block.insts = new_insts
    return mod


def optimize_module(mod: WIRModule, max_inline_insts: int = 4) -> WIRModule:
    inline_small_pure_functions(mod, max_insts=max_inline_insts)
    for fn in mod.functions:
        eliminate_unreachable_blocks(fn)
        eliminate_dead_code(fn)
    return mod


def main() -> int:
    x = WIRValue("%x", "i64")
    dead = WIRValue("%dead", "i64")
    used = WIRValue("%used", "i64")
    fn = WIRFunction(
        name="main",
        params=[x],
        return_type="i64",
        blocks=[
            WIRBlock(
                label="entry",
                insts=[
                    WIRInst(op="add", args=[x, x], result=dead),
                    WIRInst(op="mul", args=[x, x], result=used),
                    WIRInst(op="ret", args=[used]),
                ],
            ),
            WIRBlock(
                label="dead_block",
                insts=[WIRInst(op="ret", args=[x])],
            ),
        ],
    )
    mod = WIRModule(functions=[fn])
    optimize_module(mod)
    assert len(fn.blocks) == 1
    assert len(fn.blocks[0].insts) == 2
    print("WHISP-057 OPT DCE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
