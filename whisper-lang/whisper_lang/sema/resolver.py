"""Identifier resolution & duplicate/undefined diagnostics for Whisper Lang (WHISP-027).

Provides lexical scope-stack symbol resolution, duplicate-definition detection,
and undefined-identifier diagnostics with typo suggestions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Symbol:
    name: str
    kind: str  # "let", "var", "fn", "param", "struct"
    mutable: bool = False
    line: int = 1
    col: int = 1


@dataclass(frozen=True)
class SemaDiagnostic:
    code: str
    message: str
    line: int
    col: int
    hint: Optional[str] = None


def _edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        return _edit_distance(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


class ScopeResolver:
    """Lexical scope-stack identifier resolver."""

    def __init__(self) -> None:
        self._scopes: List[Dict[str, Symbol]] = [{}]
        self.diagnostics: List[SemaDiagnostic] = []

    def push_scope(self) -> None:
        self._scopes.append({})

    def pop_scope(self) -> None:
        if len(self._scopes) <= 1:
            raise RuntimeError("Cannot pop global scope")
        self._scopes.pop()

    def define(self, sym: Symbol) -> bool:
        current = self._scopes[-1]
        if sym.name in current:
            prev = current[sym.name]
            self.diagnostics.append(
                SemaDiagnostic(
                    code="E_DUPLICATE_DEF",
                    message=f"Duplicate definition of {sym.name!r} in same scope",
                    line=sym.line,
                    col=sym.col,
                    hint=f"previously defined at line {prev.line}:{prev.col}",
                )
            )
            return False
        current[sym.name] = sym
        return True

    def resolve(self, name: str, line: int = 1, col: int = 1) -> Optional[Symbol]:
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]

        # Collect candidates for "did you mean?" hint
        candidates = [k for scope in self._scopes for k in scope.keys()]
        best: Optional[str] = None
        best_dist = 3
        for cand in candidates:
            d = _edit_distance(name, cand)
            if d < best_dist:
                best_dist = d
                best = cand

        hint = f"did you mean {best!r}?" if best is not None else None
        self.diagnostics.append(
            SemaDiagnostic(
                code="E_UNDEFINED_IDENT",
                message=f"Undefined identifier {name!r}",
                line=line,
                col=col,
                hint=hint,
            )
        )
        return None


def main() -> int:
    r = ScopeResolver()
    assert r.define(Symbol("count", "let", mutable=False, line=1, col=5))
    assert r.define(Symbol("helper", "fn", line=2, col=4))

    # Duplicate in same scope
    assert not r.define(Symbol("count", "var", mutable=True, line=3, col=5))
    assert r.diagnostics[-1].code == "E_DUPLICATE_DEF"

    # Inner scope shadowing is allowed and resolves to inner symbol
    r.push_scope()
    assert r.define(Symbol("count", "var", mutable=True, line=5, col=9))
    resolved = r.resolve("count", line=6, col=10)
    assert resolved is not None and resolved.mutable is True and resolved.line == 5
    r.pop_scope()

    # Outer scope still resolves to original immutable count
    outer = r.resolve("count", line=8, col=5)
    assert outer is not None and outer.mutable is False and outer.line == 1

    # Undefined identifier with typo suggestion
    missing = r.resolve("cuont", line=9, col=5)
    assert missing is None
    assert r.diagnostics[-1].code == "E_UNDEFINED_IDENT"
    assert r.diagnostics[-1].hint == "did you mean 'count'?"

    print("WHISP-027_RESOLVER_PASS: scope resolution, duplicate & undefined diagnostics verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
