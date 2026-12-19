"""Tests for WIR dead-code elimination & basic inlining (WHISP-057)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.ir.opt_dce import optimize_module
from whisper_lang.ir.verifier import WIRBlock, WIRFunction, WIRInst, WIRModule, WIRValue


def test_preserves_side_effects_and_shrinks_ir() -> None:
    x = WIRValue("%x", "i64")
    dead1 = WIRValue("%dead1", "i64")
    dead2 = WIRValue("%dead2", "i64")
    side = WIRValue("%side", "i64")
    sq = WIRValue("%sq", "i64")
    p = WIRValue("%p", "i64")

    helper = WIRFunction(
        name="square",
        params=[p],
        return_type="i64",
        blocks=[
            WIRBlock(
                label="entry",
                insts=[
                    WIRInst(op="mul", args=[p, p], result=sq),
                    WIRInst(op="ret", args=[sq]),
                ],
            )
        ],
    )
    caller = WIRFunction(
        name="main",
        params=[x],
        return_type="i64",
        blocks=[
            WIRBlock(
                label="entry",
                insts=[
                    WIRInst(op="add", args=[x, x], result=dead1),
                    WIRInst(op="mul", args=[dead1, x], result=dead2),
                    WIRInst(op="print", args=[x], result=side),
                    WIRInst(op="call", args=[x], result=sq, target_blocks=["square"]),
                    WIRInst(op="ret", args=[sq]),
                ],
            ),
            WIRBlock(label="unreachable", insts=[WIRInst(op="ret", args=[x])]),
        ],
    )

    mod = WIRModule(functions=[helper, caller])
    optimize_module(mod)

    # Unreachable block removed
    assert [b.label for b in caller.blocks] == ["entry"]
    ops = [i.op for i in caller.blocks[0].insts]
    # Dead pure ops removed, side-effecting print preserved, call inlined
    assert "print" in ops
    assert "call" not in ops
    assert ops.count("add") == 0
