"""Immutable semantic types, distinct from source-level AST type references.

Equality and hashing include type constructors, ordered components and nominal
struct/enum names. Field and variant order is retained for later layout passes.
"""
from __future__ import annotations

import sys

if __name__ == "__main__":
    # Do not shadow the standard-library types module during direct execution.
    sys.path.pop(0)

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


class TypeError(ValueError):
    """Malformed Whisper semantic type (not Python's built-in TypeError)."""


class Type(ABC):
    @abstractmethod
    def __str__(self) -> str:
        raise NotImplementedError


def _type(value: Type) -> None:
    if not isinstance(value, Type):
        raise TypeError("type components must be semantic Type instances")


def _name(value: str) -> None:
    if not isinstance(value, str) or not value.isidentifier():
        raise TypeError("type, field and variant names must be identifiers")


def _sequence(values) -> tuple[Type, ...]:
    result = tuple(values)
    for value in result:
        _type(value)
    return result


@dataclass(frozen=True)
class PrimitiveType(Type):
    name: str

    def __post_init__(self):
        if self.name not in ("Int", "Float", "Bool", "String", "Unit", "PyObject"):
            raise TypeError(f"unknown primitive type: {self.name}")

    def __str__(self):
        return self.name


INT = Int = PrimitiveType("Int")
FLOAT = Float = PrimitiveType("Float")
BOOL = Bool = PrimitiveType("Bool")
STRING = String = PrimitiveType("String")
UNIT = Unit = PrimitiveType("Unit")
PYOBJECT = PyObject = PrimitiveType("PyObject")


@dataclass(frozen=True)
class ListType(Type):
    element: Type

    def __post_init__(self):
        _type(self.element)

    def __str__(self):
        return f"List<{self.element}>"


@dataclass(frozen=True)
class MapType(Type):
    key: Type
    value: Type

    def __post_init__(self):
        _type(self.key)
        _type(self.value)

    def __str__(self):
        return f"Map<{self.key}, {self.value}>"


@dataclass(frozen=True)
class TupleType(Type):
    elements: tuple[Type, ...]

    def __post_init__(self):
        object.__setattr__(self, "elements", _sequence(self.elements))

    def __str__(self):
        body = ", ".join(map(str, self.elements))
        return f"({body}{',' if len(self.elements) == 1 else ''})"


@dataclass(frozen=True)
class OptionType(Type):
    inner: Type

    def __post_init__(self):
        _type(self.inner)

    def __str__(self):
        return f"Option<{self.inner}>"


@dataclass(frozen=True)
class ResultType(Type):
    ok: Type
    error: Type

    def __post_init__(self):
        _type(self.ok)
        _type(self.error)

    def __str__(self):
        return f"Result<{self.ok}, {self.error}>"


@dataclass(frozen=True)
class StructType(Type):
    name: str
    fields: tuple[tuple[str, Type], ...] = ()

    def __post_init__(self):
        _name(self.name)
        fields = tuple((name, value) for name, value in self.fields)
        seen = set()
        for name, value in fields:
            _name(name)
            _type(value)
            if name in seen:
                raise TypeError(f"duplicate struct field: {name}")
            seen.add(name)
        object.__setattr__(self, "fields", fields)

    def __str__(self):
        body = ", ".join(f"{name}: {value}" for name, value in self.fields)
        return f"Struct {self.name} {{ {body} }}" if body else f"Struct {self.name} {{}}"


@dataclass(frozen=True)
class EnumType(Type):
    name: str
    variants: tuple[tuple[str, tuple[Type, ...]], ...] = ()

    def __post_init__(self):
        _name(self.name)
        variants = tuple((name, _sequence(payload)) for name, payload in self.variants)
        seen = set()
        for name, _payload in variants:
            _name(name)
            if name in seen:
                raise TypeError(f"duplicate enum variant: {name}")
            seen.add(name)
        object.__setattr__(self, "variants", variants)

    def __str__(self):
        variants = [
            name + (f"({', '.join(map(str, payload))})" if payload else "")
            for name, payload in self.variants
        ]
        body = ", ".join(variants)
        return f"Enum {self.name} {{ {body} }}" if body else f"Enum {self.name} {{}}"


@dataclass(frozen=True)
class FunctionType(Type):
    parameters: tuple[Type, ...]
    returns: Type = UNIT

    def __post_init__(self):
        object.__setattr__(self, "parameters", _sequence(self.parameters))
        _type(self.returns)

    def __str__(self):
        return f"Fn({', '.join(map(str, self.parameters))}) -> {self.returns}"


List = ListType
Map = MapType
Tuple = TupleType
Option = OptionType
Result = ResultType
Struct = StructType
Enum = EnumType
Fn = FunctionType
FnType = FunctionType


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    rc = pytest.main([str(root / "tests" / "test_whisp_030_types.py"), "-q"])
    if rc == 0:
        print("WHISP030_TYPES_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
