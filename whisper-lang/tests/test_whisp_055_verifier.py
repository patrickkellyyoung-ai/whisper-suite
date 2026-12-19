"""Tests for WIR verifier (WHISP-055)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.ir.verifier import (
    WIRBlock,
    WIRFunction,
    WIRInst,
    WIRModule,
    WIRValue,
    verify_function,
    verify_module,
)


def test_valid_wir_module_passes() -> None:
    x = WIRValue("%x", "i64")
    y = WIRValue("%y", "i64")
    res = WIRValue("%res", "i64")
    fn = WIRFunction(
        name="mul_fn",
        params=[x, y],
        return_type="i64",
        blocks=[
            WIRBlock(
                label="entry",
                insts=[
                    WIRInst(op="mul", args=[x, y], result=res),
                    WIRInst(op="ret", args=[res]),
                ],
            )
        ],
    )
    assert verify_module(WIRModule(functions=[fn])).ok is True


def test_rejects_malformed_wir() -> None:
    x = WIRValue("%x", "i64")
    y_f64 = WIRValue("%y", "f64")
    out = WIRValue("%out", "i64")

    # Type mismatch + duplicate SSA def + missing terminator
    bad = WIRFunction(
        name="bad_fn",
        params=[x, y_f64],
        return_type="i64",
        blocks=[
            WIRBlock(
                label="entry",
                insts=[
                    WIRInst(op="add", args=[x, y_f64], result=out),
                    WIRInst(op="add", args=[x, x], result=out),
                ],
            )
        ],
    )
    res = verify_function(bad)
    assert res.ok is False
    assert any("invalid operand types" in e for e in res.errors)
    assert any("duplicate SSA def" in e for e in res.errors)
    assert any("does not end with a terminator" in e for e in res.errors)
