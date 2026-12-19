"""WHISP-077: Python <-> Whisper bidirectional value marshaler.

The pyimport bridge (WHISP-076) needs values to cross the Python/Whisper
boundary without changing meaning. This module is that crossing, with the
rules written down where they can be tested:

  Python -> Whisper
    bool/int/float/str   pass through as themselves (bool checked before
                         int: in Python bool subclasses int, in Whisper
                         they are different types, and the marshaler
                         must not blur them)
    None                 -> NONE (the Whisper Option absence)
    list/tuple/set       -> WList (sets sorted by repr: deterministic)
    dict (str keys)      -> WMap; non-string keys are rejected, never
                            silently stringified
    bytes                -> WBytes (distinct from str, round-trips)
    WSome/WOk/WErr/WStruct pass through untouched (already Whisper values)
    callable             -> PythonCallable wrapper (args/results marshaled)
    anything else        -> MarshalError naming the JSON-style path

  Whisper -> Python
    WList -> list, WMap -> dict, WBytes -> bytes, NONE -> None,
    WSome -> payload, WOk -> payload, WErr -> raises MarshalError carrying
    the Whisper error (an Err crossing into Python is an exception),
    WStruct -> fields dict (default) or SimpleNamespace with
    ``__whisper_type__`` (``structs_as="namespace"``).

Cycles and nesting past ``max_depth`` are MarshalErrors, not RecursionErrors.
Equality is structural everywhere, so round-trips can be asserted exactly:
``to_python(to_whisper(x)) == x`` for JSON-like values.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_MAX_DEPTH = 100


class MarshalError(TypeError):
    """A value cannot cross the Python/Whisper boundary cleanly."""


class WList(list):
    """Whisper list: a real list, so equality with plain lists just works."""
    __slots__ = ()


class WMap(dict):
    """Whisper map: a real dict with string keys."""
    __slots__ = ()


class WBytes(bytes):
    """Whisper byte string: distinct from str, round-trips to bytes."""
    __slots__ = ()


class WStruct:
    """A typed Whisper struct value: type name plus ordered fields."""

    __slots__ = ("type_name", "fields")

    def __init__(self, type_name: str, fields: Dict[str, Any]):
        if not isinstance(type_name, str) or not type_name:
            raise MarshalError("WStruct type_name must be a non-empty string")
        self.type_name = type_name
        self.fields = dict(fields)

    def __getattr__(self, name: str) -> Any:
        try:
            return self.fields[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __eq__(self, other: Any) -> bool:
        return (
            isinstance(other, WStruct)
            and self.type_name == other.type_name
            and self.fields == other.fields
        )

    def __repr__(self) -> str:
        inner = ", ".join(f"{k}={v!r}" for k, v in self.fields.items())
        return f"WStruct({self.type_name!r}, {{{inner}}})"


@dataclass(frozen=True)
class WSome:
    value: Any


class WNoneType:
    _instance = None

    def __new__(cls) -> "WNoneType":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "NONE"

    def __bool__(self) -> bool:
        return False


NONE = WNoneType()


@dataclass(frozen=True)
class WOk:
    value: Any

    @property
    def is_ok(self) -> bool:
        return True

    @property
    def is_err(self) -> bool:
        return False


@dataclass(frozen=True)
class WErr:
    error: Any

    @property
    def is_ok(self) -> bool:
        return False

    @property
    def is_err(self) -> bool:
        return True


class PythonCallable:
    """A Python callable callable from Whisper: marshal in, marshal out."""

    def __init__(self, fn: Callable, max_depth: int = DEFAULT_MAX_DEPTH):
        self._fn = fn
        self._max_depth = max_depth

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        py_args = tuple(to_python(arg, max_depth=self._max_depth) for arg in args)
        py_kwargs = {k: to_python(v, max_depth=self._max_depth) for k, v in kwargs.items()}
        result = self._fn(*py_args, **py_kwargs)
        return to_whisper(result, max_depth=self._max_depth)

    def __repr__(self) -> str:
        return f"PythonCallable({self._fn!r})"


def _enter(container: Any, depth: int, max_depth: int, path: str, seen: set) -> None:
    if depth > max_depth:
        raise MarshalError(f"nesting deeper than max_depth={max_depth} at {path}")
    ident = id(container)
    if ident in seen:
        raise MarshalError(f"cyclic structure at {path}")
    seen.add(ident)


def to_whisper(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH, _depth: int = 0, _seen: Optional[set] = None, _path: str = "$") -> Any:
    """Convert a Python value to its Whisper representation."""
    if _seen is None:
        _seen = set()
    # Already-Whisper values pass through untouched.
    if isinstance(value, (WList, WMap, WBytes, WStruct, WSome, WNoneType, WOk, WErr)):
        return value
    if value is None:
        return NONE
    if isinstance(value, bool):  # before int: bool subclasses int in Python
        return value
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, bytes):
        return WBytes(value)
    if callable(value):
        return PythonCallable(value, max_depth=max_depth)
    if isinstance(value, (list, tuple)):
        _enter(value, _depth, max_depth, _path, _seen)
        try:
            return WList(
                to_whisper(item, max_depth=max_depth, _depth=_depth + 1, _seen=_seen, _path=f"{_path}[{i}]")
                for i, item in enumerate(value)
            )
        finally:
            _seen.discard(id(value))
    if isinstance(value, (set, frozenset)):
        _enter(value, _depth, max_depth, _path, _seen)
        try:
            ordered = sorted(value, key=repr)
            return WList(
                to_whisper(item, max_depth=max_depth, _depth=_depth + 1, _seen=_seen, _path=f"{_path}{{{i}}}")
                for i, item in enumerate(ordered)
            )
        finally:
            _seen.discard(id(value))
    if isinstance(value, dict):
        _enter(value, _depth, max_depth, _path, _seen)
        try:
            result = WMap()
            for key, item in value.items():
                if not isinstance(key, str):
                    raise MarshalError(f"Whisper map keys must be strings, got {key!r} at {_path}")
                result[key] = to_whisper(item, max_depth=max_depth, _depth=_depth + 1, _seen=_seen, _path=f"{_path}.{key}")
            return result
        finally:
            _seen.discard(id(value))
    raise MarshalError(f"cannot marshal {type(value).__name__} to Whisper at {_path}: {value!r}")


def to_python(value: Any, *, structs_as: str = "dict", max_depth: int = DEFAULT_MAX_DEPTH, _depth: int = 0, _seen: Optional[set] = None, _path: str = "$") -> Any:
    """Convert a Whisper value back to plain Python values."""
    if structs_as not in ("dict", "namespace"):
        raise ValueError(f"structs_as must be 'dict' or 'namespace', got {structs_as!r}")
    if _seen is None:
        _seen = set()
    if isinstance(value, WNoneType):
        return None
    if isinstance(value, WSome):
        return to_python(value.value, structs_as=structs_as, max_depth=max_depth, _depth=_depth + 1, _seen=_seen, _path=_path)
    if isinstance(value, WOk):
        return to_python(value.value, structs_as=structs_as, max_depth=max_depth, _depth=_depth + 1, _seen=_seen, _path=_path)
    if isinstance(value, WErr):
        raise MarshalError(f"Whisper Err crossed into Python at {_path}: {value.error!r}")
    if isinstance(value, PythonCallable):
        def _call_from_python(*args: Any, **kwargs: Any) -> Any:
            whisper_args = tuple(to_whisper(a, max_depth=max_depth) for a in args)
            whisper_kwargs = {k: to_whisper(v, max_depth=max_depth) for k, v in kwargs.items()}
            return to_python(value(*whisper_args, **whisper_kwargs), structs_as=structs_as, max_depth=max_depth)

        return _call_from_python
    if isinstance(value, WStruct):
        converted = {
            k: to_python(v, structs_as=structs_as, max_depth=max_depth, _depth=_depth + 1, _seen=_seen, _path=f"{_path}.{k}")
            for k, v in value.fields.items()
        }
        if structs_as == "namespace":
            namespace = SimpleNamespace(**converted)
            namespace.__dict__["__whisper_type__"] = value.type_name
            return namespace
        return converted
    if isinstance(value, WBytes):
        return bytes(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        _enter(value, _depth, max_depth, _path, _seen)
        try:
            return [
                to_python(item, structs_as=structs_as, max_depth=max_depth, _depth=_depth + 1, _seen=_seen, _path=f"{_path}[{i}]")
                for i, item in enumerate(value)
            ]
        finally:
            _seen.discard(id(value))
    if isinstance(value, dict):
        _enter(value, _depth, max_depth, _path, _seen)
        try:
            return {
                str(k): to_python(v, structs_as=structs_as, max_depth=max_depth, _depth=_depth + 1, _seen=_seen, _path=f"{_path}.{k}")
                for k, v in value.items()
            }
        finally:
            _seen.discard(id(value))
    if callable(value):
        return value
    raise MarshalError(f"cannot marshal {type(value).__name__} to Python at {_path}: {value!r}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    original = {"users": [{"name": "ada", "tags": ["admin", "oncall"], "active": True}], "count": 3, "ratio": 1.5, "note": None}
    whispered = to_whisper(original)
    check("nested round-trip is exact", to_python(whispered) == original)
    check("bool stays bool (not int)", type(to_whisper(True)) is bool)
    check("None becomes NONE both ways", to_whisper(None) is NONE and to_python(NONE) is None)
    struct = WStruct("User", {"name": "ada", "tags": WList(["x"])})
    check("struct fields convert", to_python(struct) == {"name": "ada", "tags": ["x"]})
    check("Some/Ok unwrap, Err raises",
          to_python(WSome(7)) == 7 and to_python(WOk("v")) == "v")
    err_raised = False
    try:
        to_python(WErr("boom"))
    except MarshalError:
        err_raised = True
    check("Err crossing to Python raises MarshalError", err_raised)

    def py_sum(items):
        return {"total": sum(items)}

    bridged = to_whisper(py_sum)
    out = bridged(WList([1, 2, 3]))
    check("callback round-trip (Whisper->Python->Whisper)", isinstance(out, WMap) and out["total"] == 6)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"WHISP077_MARSHAL_FAIL {failed}/{len(checks)}")
        return 1
    print(f"WHISP077_MARSHAL_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
