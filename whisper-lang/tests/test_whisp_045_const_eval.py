import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.const_eval import Binary, ConstError, Lit, Unary, eval_const


def test_arithmetic_and_string_concat():
    assert eval_const(Binary("+", Lit(2), Binary("*", Lit(3), Lit(4)))) == 14
    assert eval_const(Binary("/", Lit(7), Lit(2))) == 3.5
    assert eval_const(Binary("+", Lit("go"), Lit("od"))) == "good"
    assert eval_const(Binary("<", Lit("a"), Lit("b"))) is True


def test_bool_logic():
    assert eval_const(Binary("||", Lit(False), Unary("!", Lit(False)))) is True
    assert eval_const(Binary("==", Lit(1), Lit(1.0))) is True
    assert eval_const(Unary("-", Lit(4))) == -4


def test_unsafe_ops_are_rejected():
    try:
        eval_const(Binary("/", Lit(1), Lit(0)))
        raise AssertionError("div0")
    except ConstError as exc:
        assert exc.code == "div0"
    try:
        eval_const(Binary("+", Lit("n"), Lit(1)))
        raise AssertionError("mixed")
    except ConstError as exc:
        assert exc.code == "type"
    try:
        eval_const(Binary("&&", Lit(1), Lit(True)))
        raise AssertionError("and")
    except ConstError as exc:
        assert exc.code == "type"
