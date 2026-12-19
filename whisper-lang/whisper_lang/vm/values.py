"""Runtime values for the Whisper VM."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


class ValueError_(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _freeze(value: "Value") -> tuple:
    return (type(value).__name__, value._hash_key())


@dataclass(frozen=True)
class Int:
    n: int

    def format(self) -> str:
        return str(self.n)

    def _hash_key(self) -> tuple:
        return (self.n,)


@dataclass(frozen=True)
class Float:
    n: float

    def format(self) -> str:
        return repr(self.n)

    def _hash_key(self) -> tuple:
        return (self.n,)


@dataclass(frozen=True)
class Bool:
    n: bool

    def format(self) -> str:
        return "true" if self.n else "false"

    def _hash_key(self) -> tuple:
        return (self.n,)


@dataclass(frozen=True)
class Str:
    text: str

    def format(self) -> str:
        return '"' + self.text.replace("\\", "\\\\").replace('"', '\\"') + '"'

    def _hash_key(self) -> tuple:
        return (self.text,)


@dataclass(frozen=True)
class List:
    items: tuple

    def format(self) -> str:
        return "[" + ", ".join(item.format() for item in self.items) + "]"

    def _hash_key(self) -> tuple:
        return tuple(_freeze(item) for item in self.items)


@dataclass(frozen=True)
class Map:
    items: tuple  # sorted (key, value) pairs

    def format(self) -> str:
        body = ", ".join(f"{key.format()}: {val.format()}" for key, val in self.items)
        return "{" + body + "}"

    def _hash_key(self) -> tuple:
        return tuple((_freeze(k), _freeze(v)) for k, v in self.items)


@dataclass(frozen=True)
class Struct:
    name: str
    fields: tuple

    def format(self) -> str:
        body = ", ".join(f"{name}: {value.format()}" for name, value in self.fields)
        return f"{self.name} {{ {body} }}"

    def _hash_key(self) -> tuple:
        return (self.name, tuple((name, _freeze(value)) for name, value in self.fields))


@dataclass(frozen=True)
class Enum:
    type_name: str
    variant: str
    payload: tuple = ()

    def format(self) -> str:
        if not self.payload:
            return f"{self.type_name}::{self.variant}"
        inner = ", ".join(item.format() for item in self.payload)
        return f"{self.type_name}::{self.variant}({inner})"

    def _hash_key(self) -> tuple:
        return (self.type_name, self.variant, tuple(_freeze(item) for item in self.payload))


@dataclass(frozen=True)
class Option:
    value: object  # Value or None

    def format(self) -> str:
        if self.value is None:
            return "none"
        return f"some({self.value.format()})"

    def _hash_key(self) -> tuple:
        if self.value is None:
            return (None,)
        return (_freeze(self.value),)


@dataclass(frozen=True)
class Result:
    ok: bool
    value: object

    def format(self) -> str:
        tag = "ok" if self.ok else "error"
        return f"{tag}({self.value.format()})"

    def _hash_key(self) -> tuple:
        return (self.ok, _freeze(self.value))


@dataclass(frozen=True)
class PyObject:
    label: str
    identity: int

    def format(self) -> str:
        return f"<py {self.label}#{self.identity}>"

    def _hash_key(self) -> tuple:
        return (self.label, self.identity)


Value = Int | Float | Bool | Str | List | Map | Struct | Enum | Option | Result | PyObject


def wlist(items: list[Value]) -> List:
    return List(tuple(items))


def wmap(pairs: list[tuple[Value, Value]]) -> Map:
    return Map(tuple(sorted(pairs, key=lambda pair: pair[0].format())))


def whash(value: Value) -> int:
    return hash(_freeze(value))


def main() -> None:
    point = Struct("Point", (("x", Int(1)), ("y", Int(2))))
    other = Struct("Point", (("x", Int(1)), ("y", Int(2))))
    if point != other or whash(point) != whash(other):
        raise SystemExit("struct equality failed")
    if point.format() != "Point { x: 1, y: 2 }":
        raise SystemExit(point.format())
    left = wmap([(Str("b"), Int(2)), (Str("a"), Int(1))])
    right = wmap([(Str("a"), Int(1)), (Str("b"), Int(2))])
    if left != right or left.format() != '{"a": 1, "b": 2}':
        raise SystemExit(left.format())
    none = Option(None)
    some = Option(Bool(True))
    if none.format() != "none" or some.format() != "some(true)":
        raise SystemExit("option format")
    err = Result(False, Str("missing"))
    if err.format() != 'error("missing")':
        raise SystemExit(err.format())
    color = Enum("Color", "Red")
    if color.format() != "Color::Red" or whash(color) != whash(Enum("Color", "Red")):
        raise SystemExit("enum")
    py = PyObject("list", id([]))
    if not py.format().startswith("<py list#"):
        raise SystemExit(py.format())
    if wlist([Int(1), Int(1)]) == wlist([Int(1)]):
        raise SystemExit("lists collapsed")
    print("kinds=11 equal_struct=1 map_sorted=1")
    print("WHISP-058_OK")
    print("PASS")


if __name__ == "__main__":
    main()
