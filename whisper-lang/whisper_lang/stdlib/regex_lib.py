"""Standalone std.regex: Result-wrapped Unicode regex operations.

match searches anywhere and returns Option(Map{start, end, text, groups, named}).
find_all returns every such map, preserving optional and named captures.
replace supports numbered/named backreferences; split retains captured separators.
Indices are Unicode code-point offsets. Patterns use Python's regex semantics,
including backtracking; this module does not promise execution time bounds.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from whisper_lang.stdlib import strings
from whisper_lang.vm.values import Int, List, Map, Option, Result, Str, wmap

IGNORECASE = int(re.IGNORECASE)
MULTILINE = int(re.MULTILINE)
DOTALL = int(re.DOTALL)
VERBOSE = int(re.VERBOSE)
ASCII = int(re.ASCII)
UNICODE = int(re.UNICODE)
_FLAGS = IGNORECASE | MULTILINE | DOTALL | VERBOSE | ASCII | UNICODE
__all__ = ["compile", "match", "find_all", "replace", "split", "CompiledRegex",
           "IGNORECASE", "MULTILINE", "DOTALL", "VERBOSE", "ASCII", "UNICODE"]


def _err(code: str, message: str, position: int = -1) -> Result:
    return Result(False, wmap([(Str("code"), Str(code)), (Str("message"), Str(message)),
                               (Str("position"), Int(position))]))


def _text(value: str | Str, name: str) -> str:
    if isinstance(value, Str):
        return value.text
    if isinstance(value, str):
        return value
    raise strings.StrError("BAD_TYPE", f"{name} must be str or Str")


def _number(value: int | Int, name: str) -> int:
    if isinstance(value, Int):
        value = value.n
    if isinstance(value, bool) or not isinstance(value, int):
        raise strings.StrError("BAD_TYPE", f"{name} must be int or Int")
    if value < 0:
        raise strings.StrError("BAD_VALUE", f"{name} must be nonnegative")
    return value


def _value(value):
    if value is None:
        return Option(None)
    if isinstance(value, str):
        return Str(value)
    if isinstance(value, int):
        return Int(value)
    if isinstance(value, list):
        return List(tuple(_value(item) for item in value))
    if isinstance(value, dict):
        return wmap([(Str(key), _value(item)) for key, item in value.items()])
    raise TypeError(f"unexpected regex result: {type(value).__name__}")


@dataclass(frozen=True)
class CompiledRegex:
    _pattern: re.Pattern[str]

    def match(self, text: str | Str) -> Result:
        return match(self, text)

    def find_all(self, text: str | Str) -> Result:
        return find_all(self, text)

    def replace(self, text: str | Str, replacement: str | Str, count: int | Int = 0) -> Result:
        return replace(self, text, replacement, count)

    def split(self, text: str | Str, maxsplit: int | Int = 0) -> Result:
        return split(self, text, maxsplit)


def compile(pattern: str | Str | CompiledRegex, flags: int | Int = 0) -> Result:
    try:
        flags = _number(flags, "flags")
        if flags & ~_FLAGS:
            return _err("regex_bad_flags", "unsupported regex flags (DEBUG and LOCALE are not supported)")
        if isinstance(pattern, CompiledRegex):
            if flags:
                return _err("regex_bad_flags", "cannot override flags on a compiled pattern")
            return Result(True, pattern)
        pattern = _text(pattern, "pattern")
        return Result(True, CompiledRegex(re.compile(pattern, flags)))
    except strings.StrError as exc:
        return _err("regex_" + exc.code.lower(), exc.detail)
    except re.error as exc:
        return _err("regex_bad_pattern", str(exc), exc.pos if exc.pos is not None else -1)
    except ValueError as exc:
        return _err("regex_bad_flags", str(exc))


def _execute(pattern, text, flags, operation: Callable[[re.Pattern[str], str], object]) -> Result:
    compiled = compile(pattern, flags)
    if not compiled.ok:
        return compiled
    try:
        return Result(True, operation(compiled.value._pattern, _text(text, "text")))
    except strings.StrError as exc:
        return _err("regex_" + exc.code.lower(), exc.detail)


def match(pattern: str | Str | CompiledRegex, text: str | Str, flags: int | Int = 0) -> Result:
    def search(p, t):
        record = strings.regex_search(p.pattern, t, p.flags)
        return Option(None if record is None else _value(record))
    return _execute(pattern, text, flags, search)


def find_all(pattern: str | Str | CompiledRegex, text: str | Str, flags: int | Int = 0) -> Result:
    return _execute(pattern, text, flags,
                    lambda p, t: _value(strings.regex_find_all(p.pattern, t, p.flags)))


def replace(pattern: str | Str | CompiledRegex, text: str | Str, replacement: str | Str,
            count: int | Int = 0, flags: int | Int = 0) -> Result:
    def substitute(p, t):
        return Str(strings.regex_replace(p.pattern, t, _text(replacement, "replacement"),
                                         _number(count, "count"), p.flags))
    try:
        return _execute(pattern, text, flags, substitute)
    except (re.error, IndexError) as exc:
        position = getattr(exc, "pos", None)
        return _err("regex_bad_replacement", str(exc), -1 if position is None else position)


def split(pattern: str | Str | CompiledRegex, text: str | Str,
          maxsplit: int | Int = 0, flags: int | Int = 0) -> Result:
    return _execute(pattern, text, flags,
                    lambda p, t: _value(p.split(t, maxsplit=_number(maxsplit, "maxsplit"))))


EXPORTS = {name: globals()[name] for name in __all__}


def main() -> int:
    import pytest
    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v02" / "test_whisp_299_regex.py"), "-q"])
    if result == 0:
        print("WHISP299_REGEX_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
