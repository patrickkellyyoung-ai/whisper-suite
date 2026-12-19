"""WHISP-053: Test HIR-to-WIR control-flow & match lowering."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ir.lower_cfg import CfgLowerer


def test_lower_cfg_produces_valid_terminating_cfgs() -> None:
    low = CfgLowerer()

    g_if = low.lower_if_else("x > 0", ["y = 1"], ["y = 2"])
    assert len(g_if.blocks) == 4 and g_if.blocks["merge_0"].terminator == "ret"

    g_while = low.lower_while("i < 10", ["i += 1"], has_break=True)
    assert len(g_while.blocks) == 4

    g_match = low.lower_match("tag", [("1", ["a = 10"]), ("2", ["a = 20"])], ["a = 0"])
    assert "arm_0" in g_match.blocks and "arm_default" in g_match.blocks


if __name__ == "__main__":
    test_lower_cfg_produces_valid_terminating_cfgs()
    print("WHISP-053 PASS: CfgLowerer produced valid terminating CFGs for if/while/match.")
