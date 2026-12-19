import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_asserts import emit_assert_eq, emit_assert_ne, emit_assert_true


def test_native_asserts_codegen():
    eq_code = emit_assert_eq("x", "42", "app.wh", 12)
    assert "assert_eq!(x, 42" in eq_code
    assert "app.wh:12" in eq_code

    ne_code = emit_assert_ne("a", "b", "app.wh", 15)
    assert "assert_ne!(a, b" in ne_code
    assert "app.wh:15" in ne_code

    true_code = emit_assert_true("ok", "app.wh", 20)
    assert "std::process::exit(1)" in true_code


if __name__ == "__main__":
    test_native_asserts_codegen()
    print("WHISP-262_PASS")
