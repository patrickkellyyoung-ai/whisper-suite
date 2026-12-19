import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_ranges import emit_rust_for_range, emit_rust_range


def test_native_ranges_codegen():
    assert emit_rust_range("0", "n") == "(0..n)"
    assert emit_rust_range("0", "n", inclusive=True) == "(0..=n)"
    assert emit_rust_range("0", "10", step="2") == "(0..10).step_by(2)"
    assert emit_rust_range("0", "5", inclusive=True, reverse=True) == "(0..=5).rev()"
    loop = emit_rust_for_range("i", "0", "n", "sum += i;")
    assert "for i in (0..n)" in loop


if __name__ == "__main__":
    test_native_ranges_codegen()
    print("WHISP-260_PASS")
