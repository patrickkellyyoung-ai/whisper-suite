"""Immutability-by-default & var mutability checker for Whisper (.wh)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence


class MutabilityError(TypeError):
    """Raised when attempting to reassign an immutable binding."""

    def __init__(self, message: str, name: str, line: int) -> None:
        super().__init__(f"{message} (line {line})")
        self.name = name
        self.line = line


@dataclass(frozen=True)
class BindingInfo:
    name: str
    mutable: bool
    line: int


class MutabilityChecker:
    """Tracks immutable `let` and mutable `var` / `let mut` bindings."""

    def __init__(self) -> None:
        self.bindings: Dict[str, BindingInfo] = {}

    def declare(self, name: str, mutable: bool = False, line: int = 1) -> BindingInfo:
        info = BindingInfo(name=name, mutable=mutable, line=line)
        self.bindings[name] = info
        return info

    def assign(self, name: str, line: int = 1) -> None:
        if name not in self.bindings:
            raise MutabilityError(f"Assignment to undeclared variable '{name}'", name, line)
        info = self.bindings[name]
        if not info.mutable:
            raise MutabilityError(
                f"Cannot reassign immutable binding '{name}' (declared at line {info.line}); use 'var' or 'let mut'",
                name,
                line,
            )

    def check_source(self, source: str) -> List[MutabilityError]:
        errors: List[MutabilityError] = []
        for idx, raw in enumerate(source.splitlines(), start=1):
            ln = raw.strip()
            if not ln or ln.startswith("#"):
                continue
            m_let_mut = re.match(r"^let\s+mut\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", ln)
            if m_let_mut:
                self.declare(m_let_mut.group(1), mutable=True, line=idx)
                continue
            m_var = re.match(r"^var\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", ln)
            if m_var:
                self.declare(m_var.group(1), mutable=True, line=idx)
                continue
            m_let = re.match(r"^let\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", ln)
            if m_let:
                self.declare(m_let.group(1), mutable=False, line=idx)
                continue
            m_assign = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\+|-|\*|/)?=", ln)
            if m_assign:
                try:
                    self.assign(m_assign.group(1), line=idx)
                except MutabilityError as exc:
                    errors.append(exc)
        return errors
