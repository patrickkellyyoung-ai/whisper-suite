"""WHISP-111: Test LSP autocomplete & symbol hover."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.lsp.completion import complete_symbols, hover_symbol


def test_lsp_completion_and_hover() -> None:
    src = """
type Point:
    x: int
    y: int

fn distance(p: Point) -> int:
    let scale: int = 2
    return scale
"""
    comps = complete_symbols(src, prefix="sc")
    assert any(c.label == "scale" and c.kind == "variable" for c in comps)

    all_labels = {c.label for c in complete_symbols(src)}
    assert {"Point", "x", "y", "distance", "scale", "return"}.issubset(all_labels)

    assert hover_symbol(src, "distance") == "fn distance(p: Point) -> int"
    assert hover_symbol(src, "scale") == "let scale: int"
    assert hover_symbol(src, "x") == "Point.x: int"


if __name__ == "__main__":
    test_lsp_completion_and_hover()
    print("WHISP-111 PASS: LSP autocomplete and symbol hover returned accurate results.")
