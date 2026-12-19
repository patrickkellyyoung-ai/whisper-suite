import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_math import emit_math_intrinsic


def test_native_math_codegen():
    assert emit_math_intrinsic("sqrt", ["9.0"]) == "(9.0 as f64).sqrt()"
    assert emit_math_intrinsic("sin", ["x"]) == "(x as f64).sin()"
    assert emit_math_intrinsic("cos", ["x"]) == "(x as f64).cos()"
    assert emit_math_intrinsic("pow", ["2.0", "3.0"], is_float=True) == "(2.0 as f64).powf(3.0 as f64)"
    assert emit_math_intrinsic("pow", ["2", "3"], is_float=False) == "(2 as i64).pow(3 as u32)"
    assert emit_math_intrinsic("abs", ["-5"]) == "(-5).abs()"
    assert emit_math_intrinsic("min", ["a", "b"]) == "(a).min(b)"
    assert emit_math_intrinsic("max", ["a", "b"]) == "(a).max(b)"


if __name__ == "__main__":
    test_native_math_codegen()
    print("WHISP-246_PASS")
