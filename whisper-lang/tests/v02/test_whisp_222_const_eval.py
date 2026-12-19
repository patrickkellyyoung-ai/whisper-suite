import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.const_eval import ConstEvaluator, StaticAssertError


def test_const_eval_and_static_assert():
    ev = ConstEvaluator()
    assert ev.define_const("BUF_SIZE", "1024 * 4") == 4096
    assert ev.define_const("DOUBLE_BUF", "BUF_SIZE * 2") == 8192
    ev.static_assert("DOUBLE_BUF == 8192")

    try:
        ev.static_assert("BUF_SIZE > 10000", "buffer too small")
        assert False, "Expected StaticAssertError"
    except StaticAssertError as exc:
        assert "buffer too small" in str(exc)


if __name__ == "__main__":
    test_const_eval_and_static_assert()
    print("WHISP-222_PASS")
