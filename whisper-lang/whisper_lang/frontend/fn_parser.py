"""Function & lambda declaration parser for Whisper (.wh).

Parses `fun` declarations, typed/untyped params, defaults, return types, bodies,
and arrow lambdas (x => x*2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from whisper_lang.frontend.ast_nodes import Span


@dataclass(frozen=True)
class FnParam:
    name: str
    type_name: Optional[str] = None
    default: Optional[str] = None


@dataclass(frozen=True)
class FnDeclNode:
    name: str
    params: list[FnParam]
    return_type: Optional[str]
    body: str
    is_async: bool = False


@dataclass(frozen=True)
class LambdaNode:
    params: list[str]
    body: str


_FN_RE = re.compile(
    r"^(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*(?:->\s*([A-Za-z_][A-Za-z0-9_\[\]]*))?\s*\{(.*)\}\s*$",
    re.DOTALL,
)

_LAMBDA_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*=>\s*(.+)$",
    re.DOTALL,
)


def _parse_params(param_str: str) -> list[FnParam]:
    """Parse parameter list string into FnParam objects."""
    if not param_str.strip():
        return []
    params = []
    for part in param_str.split(","):
        part = part.strip()
        if not part:
            continue
        # Split on = for default value
        if "=" in part:
            left, default = part.split("=", 1)
            left = left.strip()
            default = default.strip()
        else:
            left = part
            default = None
        # Split on : for type annotation
        if ":" in left:
            name, ty = left.split(":", 1)
            name = name.strip()
            ty = ty.strip()
        else:
            name = left.strip()
            ty = None
        params.append(FnParam(name=name, type_name=ty, default=default))
    return params


def parse_fn_decl(source: str) -> FnDeclNode:
    """Parse a function declaration string into FnDeclNode."""
    s = source.strip()
    m = _FN_RE.match(s)
    if not m:
        raise SyntaxError(f"Invalid function declaration: {source!r}")
    name, params_str, return_type, body = m.groups()
    params = _parse_params(params_str)
    is_async = s.startswith("async")
    return FnDeclNode(
        name=name,
        params=params,
        return_type=return_type,
        body=body.strip(),
        is_async=is_async,
    )


def parse_lambda(source: str) -> LambdaNode:
    """Parse an arrow lambda string into LambdaNode."""
    s = source.strip()
    m = _LAMBDA_RE.match(s)
    if not m:
        raise SyntaxError(f"Invalid lambda: {source!r}")
    params_str, body = m.groups()
    params = [p.strip() for p in params_str.split(",") if p.strip()]
    return LambdaNode(params=params, body=body.strip())


def main() -> int:
    decl = parse_fn_decl("fun add(x: Int, y: Int) -> Int { x + y }")
    assert decl.name == "add"
    assert len(decl.params) == 2
    assert decl.params[0].name == "x"
    assert decl.params[0].type_name == "Int"
    assert decl.return_type == "Int"

    lam = parse_lambda("x => x * 2")
    assert lam.params == ["x"]
    assert "x * 2" in lam.body

    print("WHISP_018_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
