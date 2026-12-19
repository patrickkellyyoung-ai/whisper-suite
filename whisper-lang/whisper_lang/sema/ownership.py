"""Scoped move/copy checker for Whisper resource types.

Copy types (int, bool, float, string) stay usable after a move. Any other
type is owned: a move consumes it, and a later use in the same scope is
rejected.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

COPY_TYPES = {"int", "bool", "float", "string"}

_LET = re.compile(r"^let\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*=")
_MOVE = re.compile(r"^move\s+([A-Za-z_][A-Za-z0-9_]*)\s*$")
_USE = re.compile(r"^use\s+([A-Za-z_][A-Za-z0-9_]*)\s*$")


class OwnershipError(Exception):
    def __init__(self, message: str, name: str, line: int) -> None:
        super().__init__(f"{message} (line {line})")
        self.name = name
        self.line = line


@dataclass
class _Binding:
    name: str
    type_name: str
    moved: bool
    line: int

    @property
    def copyable(self) -> bool:
        return self.type_name in COPY_TYPES


class OwnershipChecker:
    def __init__(self) -> None:
        self._scopes: list[dict[str, _Binding]] = [{}]

    def _lookup(self, name: str) -> _Binding | None:
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]
        return None

    def declare(self, name: str, type_name: str, line: int) -> None:
        self._scopes[-1][name] = _Binding(name, type_name, False, line)

    def move(self, name: str, line: int) -> None:
        binding = self._lookup(name)
        if binding is None:
            raise OwnershipError(f"move of undeclared '{name}'", name, line)
        if binding.moved and not binding.copyable:
            raise OwnershipError(f"move of already moved '{name}'", name, line)
        if not binding.copyable:
            binding.moved = True

    def use(self, name: str, line: int) -> None:
        binding = self._lookup(name)
        if binding is None:
            raise OwnershipError(f"use of undeclared '{name}'", name, line)
        if binding.moved and not binding.copyable:
            raise OwnershipError(f"use after move of owned '{name}'", name, line)

    def push_scope(self) -> None:
        self._scopes.append({})

    def pop_scope(self) -> None:
        if len(self._scopes) == 1:
            raise OwnershipError("unbalanced scope", "", 0)
        self._scopes.pop()

    def check_source(self, source: str) -> None:
        for line_no, raw in enumerate(source.splitlines(), start=1):
            line = raw.split("//", 1)[0].strip()
            if not line:
                continue
            if line == "{":
                self.push_scope()
                continue
            if line == "}":
                self.pop_scope()
                continue
            let = _LET.match(line)
            if let:
                self.declare(let.group(1), let.group(2), line_no)
                continue
            move = _MOVE.match(line)
            if move:
                self.move(move.group(1), line_no)
                continue
            use = _USE.match(line)
            if use:
                self.use(use.group(1), line_no)
                continue
            raise OwnershipError(f"unrecognized statement {line!r}", "", line_no)


def check(source: str) -> None:
    OwnershipChecker().check_source(source)
