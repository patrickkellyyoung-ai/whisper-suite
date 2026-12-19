"""WHISP-110: Test LSP live syntax & semantic diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.lsp.diagnostics import publish_diagnostics


def test_lsp_live_diagnostics() -> None:
    uri = "file:///demo.wh"
    broken = "not valid whisper syntax\n"
    d_bad = publish_diagnostics(uri, broken)
    assert len(d_bad) >= 1 and d_bad[0].severity == 1

    fixed = "fn main() -> int:\n    let x = 1\n    return x\n"
    d_ok = publish_diagnostics(uri, fixed)
    assert d_ok == []


if __name__ == "__main__":
    test_lsp_live_diagnostics()
    print("WHISP-110 PASS: LSP live diagnostics updated on broken -> fixed .wh edits.")
