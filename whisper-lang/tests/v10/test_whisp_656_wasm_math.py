"""WHISP-656: WASM browser demo app QA.

Tests the WASM browser demo app (`examples/wasm_math_tool.wh`).
"""

from __future__ import annotations

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from pathlib import Path


def test_wasm_math_tool_exists():
    """Test that the WASM math tool demo file exists."""
    path = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang\examples\wasm_math_tool.wh")
    assert path.exists(), f"File not found: {path}"
    assert path.stat().st_size > 0, "File is empty"


def test_wasm_math_tool_has_main():
    """Test that the demo has a main function."""
    content = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang\examples\wasm_math_tool.wh").read_text(encoding="utf-8")
    assert "fun main()" in content, "Missing main function"


def test_wasm_math_tool_has_math_functions():
    """Test that the demo has math functions."""
    content = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang\examples\wasm_math_tool.wh").read_text(encoding="utf-8")
    assert "fun add(" in content, "Missing add function"
    assert "fun subtract(" in content, "Missing subtract function"
    assert "fun multiply(" in content, "Missing multiply function"
    assert "fun divide(" in content, "Missing divide function"


def test_wasm_math_tool_has_geometry():
    """Test that the demo has geometry functions."""
    content = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang\examples\wasm_math_tool.wh").read_text(encoding="utf-8")
    assert "fun circle_area(" in content, "Missing circle_area function"
    assert "fun circle_circumference(" in content, "Missing circle_circumference function"


def test_wasm_math_tool_has_number_theory():
    """Test that the demo has number theory functions."""
    content = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang\examples\wasm_math_tool.wh").read_text(encoding="utf-8")
    assert "fun factorial(" in content, "Missing factorial function"
    assert "fun fibonacci(" in content, "Missing fibonacci function"
    assert "fun is_prime(" in content, "Missing is_prime function"


def test_wasm_math_tool_calls_main():
    """Test that the demo calls main at the end."""
    content = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang\examples\wasm_math_tool.wh").read_text(encoding="utf-8")
    assert content.strip().endswith("main()"), "Demo should call main() at the end"


if __name__ == "__main__":
    test_wasm_math_tool_exists()
    test_wasm_math_tool_has_main()
    test_wasm_math_tool_has_math_functions()
    test_wasm_math_tool_has_geometry()
    test_wasm_math_tool_has_number_theory()
    test_wasm_math_tool_calls_main()
    print("WHISP-656 PASS: WASM browser demo app verified (6 tests)")
