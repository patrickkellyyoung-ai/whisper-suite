"""WHISP-108: Test standalone CLI debugger (breakpoints, step, inspect)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.debugger import WhisperDebugger


def test_debugger_breakpoint_step_and_inspect() -> None:
    src = """
fn main() -> int:
    var x = 10
    x += 5
    return x
"""
    dbg = WhisperDebugger(src, entry="main")
    dbg.set_breakpoint(1)  # before `x += 5`
    dbg.launch()
    assert dbg.paused is True
    assert dbg.call_stack() == ["main"]
    assert dbg.inspect_locals() == {"x": 10}

    dbg.step_over()
    assert dbg.inspect_locals() == {"x": 15}
    dbg.continue_exec()
    assert dbg.finished is True and dbg.return_value == 15


if __name__ == "__main__":
    test_debugger_breakpoint_step_and_inspect()
    print("WHISP-108 PASS: WhisperDebugger hit breakpoint, stepped, and inspected locals.")
