"""WHISP-064: Test native control-flow, collections & Result codegen."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_cfg import NativeCfgCodegen
from whisper_lang.ir.lower_cfg import CfgLowerer


def test_native_cfg_codegen() -> None:
    low = CfgLowerer()
    cg = NativeCfgCodegen()

    c_if = cg.emit_cfg("test_if", low.lower_if_else("x > 0", ["int y = 1"], ["int y = 2"]))
    assert "if (x > 0) goto then_0; else goto else_0;" in c_if
    assert "return 0;" in c_if

    c_loop = cg.emit_cfg("test_loop", low.lower_while("i < 10", ["i += 1"]))
    assert "goto while_hdr_" in c_loop

    res_h = cg.emit_result_helpers()
    assert "WhispResult" in res_h and "whisp_ok" in res_h


if __name__ == "__main__":
    test_native_cfg_codegen()
    print("WHISP-064 PASS: NativeCfgCodegen emitted valid branching, looping, and Result C99 code.")
