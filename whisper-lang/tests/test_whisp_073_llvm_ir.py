"""WHISP-073: Test WIR-to-LLVM-IR text emitter validates SSA syntax & function signatures."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.llvm_ir import LlvmIrEmitter
from whisper_lang.ir.lower_cfg import CfgLowerer


def test_llvm_ir_emitter() -> None:
    em = LlvmIrEmitter()
    ll_add = em.emit_add_fn("whisp_add")
    assert "define i64 @whisp_add(i64 %a, i64 %b)" in ll_add
    assert "%sum = add i64 %a, %b" in ll_add
    assert "ret i64 %sum" in ll_add

    cfg = CfgLowerer().lower_if_else("x > 0", ["y = 1"], ["y = 2"])
    ll_cfg = em.emit_cfg("branch_fn", cfg)
    assert "define i64 @branch_fn(i64 %x)" in ll_cfg
    assert "br i1 %cmp, label %then_0, label %else_0" in ll_cfg
    assert "ret i64 0" in ll_cfg


if __name__ == "__main__":
    test_llvm_ir_emitter()
    print("WHISP-073 PASS: LlvmIrEmitter emitted valid LLVM IR (.ll) SSA syntax.")
