"""Semantic type equality, recursive formatting, validation and immutability."""
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from whisper_lang.sema.types import (
    Bool, Enum, Float, Fn, Int, List, Map, Option, PrimitiveType,
    PyObject, Result, String, Struct, Tuple, TypeError, Unit,
)


def test_recursive_equality_hash_and_constructor_distinction():
    first = Map(String, List(Option(Result(Int, String))))
    second = Map(PrimitiveType("String"), List(Option(Result(PrimitiveType("Int"), String))))
    assert first == second and hash(first) == hash(second)
    assert len({first, second, Map(String, List(Option(Result(Float, String))))}) == 2
    assert List(Int) != Option(Int)
    assert Int != Float and Bool != Int and PyObject != String
    assert str(first) == "Map<String, List<Option<Result<Int, String>>>>"


def test_tuple_and_function_formatting_preserves_arity_and_order():
    assert str(Tuple([])) == "()"
    assert str(Tuple([Int])) == "(Int,)"
    assert str(Tuple([Int, String])) == "(Int, String)"
    assert Tuple([Int, String]) != Tuple([String, Int])
    assert Tuple([]) != Unit
    assert str(Fn([], Unit)) == "Fn() -> Unit"
    function = Fn([Int, List(String)], Result(Bool, String))
    assert str(function) == "Fn(Int, List<String>) -> Result<Bool, String>"
    assert function == Fn((Int, List(String)), Result(Bool, String))
    assert function != Fn([Int], Result(Bool, String))
    assert str(PyObject) == "PyObject"


def test_struct_enum_equality_and_nested_formatting():
    point = Struct("Point", [("x", Float), ("y", Float)])
    assert point == Struct("Point", (("x", Float), ("y", Float)))
    assert point != Struct("Other", [("x", Float), ("y", Float)])
    assert point != Struct("Point", [("x", Float), ("y", Int)])
    assert str(point) == "Struct Point { x: Float, y: Float }"
    choice = Enum("Choice", [("None", []), ("Some", [point])])
    assert choice == Enum("Choice", (("None", ()), ("Some", (point,))))
    assert str(choice) == "Enum Choice { None, Some(Struct Point { x: Float, y: Float }) }"
    assert str(Struct("Empty")) == "Struct Empty {}"
    assert str(Enum("Never")) == "Enum Never {}"
    assert hash(choice) == hash(Enum("Choice", [("None", ()), ("Some", [point])]))


def test_mutable_inputs_are_snapshotted_and_instances_frozen():
    parameters = [Int]
    fields = [["value", Int]]
    payload = [String]
    variants = [["Some", payload]]
    function, record, enum = Fn(parameters), Struct("Record", fields), Enum("Choice", variants)
    parameters.append(Float)
    fields[0][1] = String
    payload.append(Int)
    variants.append(["None", []])
    assert function.parameters == (Int,)
    assert record.fields == (("value", Int),)
    assert enum.variants == (("Some", (String,)),)
    with pytest.raises(FrozenInstanceError):
        function.returns = Bool
    assert {record: function}[Struct("Record", [("value", Int)])] == Fn([Int])


@pytest.mark.parametrize("factory", [
    lambda: PrimitiveType("Imaginary"),
    lambda: List("Int"),
    lambda: Map(Int, None),
    lambda: Option(123),
    lambda: Result(Int, "String"),
    lambda: Tuple([Int, "Float"]),
    lambda: Fn([None]),
    lambda: Fn([Int], "Unit"),
    lambda: Struct("bad name"),
    lambda: Struct("Record", [("x", Int), ("x", String)]),
    lambda: Enum("Choice", [("Some", [None])]),
    lambda: Enum("Choice", [("Same", []), ("Same", [Int])]),
])
def test_malformed_types_rejected(factory):
    with pytest.raises(TypeError):
        factory()


def main() -> int:
    rc = pytest.main([__file__, "-q"])
    if rc == 0:
        print("WHISP030_TYPES_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
