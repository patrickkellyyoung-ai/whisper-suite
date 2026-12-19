"""WHISP-203: Strict `let` immutability & `var` mutability checker."""
from __future__ import annotations

import re
from dataclasses import dataclass

_DECL_RE = re.compile(r"^(let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\+=|-=|\*=|/=|%=)(?!=)")
_FN_RE = re.compile(r"^fn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(([^)]*)\)")


@dataclass(frozen=True)
class MutabilityError:
    line: int
    name: str
    message: str
    suggestion: str


class MutabilityChecker:
    """Checks that `let` bindings are never reassigned while `var` bindings may be updated."""

    def check_source(self, source: str) -> list[MutabilityError]:
        errors: list[MutabilityError] = []
        # Stack of (indent_level, {name: 'let' | 'var'})
        scopes: list[tuple[int, dict[str, str]]] = [(0, {})]

        for lineno, raw_line in enumerate(source.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            indent = len(raw_line) - len(raw_line.lstrip(" \t"))
            while len(scopes) > 1 and indent < scopes[-1][0]:
                scopes.pop()

            fn_m = _FN_RE.match(stripped)
            if fn_m:
                params_str = fn_m.group(1).strip()
                fn_scope: dict[str, str] = {}
                if params_str:
                    for param in params_str.split(","):
                        pname = param.strip().split(":")[0].strip()
                        if pname:
                            fn_scope[pname] = "let"
                scopes.append((indent + 1, fn_scope))
                continue

            decl_m = _DECL_RE.match(stripped)
            if decl_m:
                kind, name = decl_m.group(1), decl_m.group(2)
                scopes[-1][1][name] = kind
                continue

            assign_m = _ASSIGN_RE.match(stripped)
            if assign_m:
                name = assign_m.group(1)
                kind = self._lookup(scopes, name)
                if kind == "let":
                    errors.append(
                        MutabilityError(
                            line=lineno,
                            name=name,
                            message=f"line {lineno}: cannot reassign immutable 'let' binding '{name}'",
                            suggestion=f"change 'let {name}' to 'var {name}' if '{name}' needs to be reassigned",
                        )
                    )
        return errors

    @staticmethod
    def _lookup(scopes: list[tuple[int, dict[str, str]]], name: str) -> str | None:
        for _, table in reversed(scopes):
            if name in table:
                return table[name]
        return None


def check_mutability(source: str) -> list[MutabilityError]:
    return MutabilityChecker().check_source(source)


def assert_mutable_safe(source: str) -> None:
    errs = check_mutability(source)
    if errs:
        formatted = "; ".join(f"{e.message} (hint: {e.suggestion})" for e in errs)
        raise ValueError(formatted)
