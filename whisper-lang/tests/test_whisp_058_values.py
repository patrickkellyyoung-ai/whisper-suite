import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.values import (
    Bool, Enum, Float, Int, Option, PyObject, Result, Str, Struct, whash, wlist, wmap,
)


def test_equality_and_hash_agree():
    a = wlist([Int(1), Str("x"), Bool(False)])
    b = wlist([Int(1), Str("x"), Bool(False)])
    assert a == b
    assert whash(a) == whash(b)
    assert a != wlist([Int(1), Str("x"), Bool(True)])


def test_formatting():
    assert Int(-4).format() == "-4"
    assert Float(1.5).format() == "1.5"
    assert Str('say "hi"').format() == '"say \\"hi\\""'
    assert Option(None).format() == "none"
    assert Result(True, Int(3)).format() == "ok(3)"
    assert Enum("Opt", "Some", (Int(3),)).format() == "Opt::Some(3)"
    point = Struct("Point", (("x", Int(1)),))
    assert point.format() == "Point { x: 1 }"


def test_map_order_does_not_change_identity():
    one = wmap([(Str("z"), Int(1)), (Str("a"), Int(2))])
    two = wmap([(Str("a"), Int(2)), (Str("z"), Int(1))])
    assert one == two
    assert one.format() == '{"a": 2, "z": 1}'
    assert whash(one) == whash(two)


def test_pyobject_is_identity_not_label():
    left = PyObject("list", 10)
    right = PyObject("list", 11)
    assert left != right
    assert left.format() == "<py list#10>"
