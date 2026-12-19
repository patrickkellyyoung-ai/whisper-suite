"""WHISP-016: Statement parser for let/var declarations & assignments."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class VarDeclStmt:
    name: str
    mutable: bool
    type_annotation: Optional[str]
    value_expr: str


@dataclass(frozen=True)
class AssignStmt:
    target: str
    op: str  # "=" | "+=" | "-=" | "*=" | "/="
    value_expr: str


_DECL_RE = re.compile(
    r"^(let|var)\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*([A-Za-z_][A-Za-z0-9_\[\]]*))?\s*=\s*(.+)$"
)
_COMPOUND_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(\+=|-=|\*=|/=)\s*(.+)$")
_IMPLICIT_LET_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*([A-Za-z_][A-Za-z0-9_\[\]]*))?\s*=\s*(.+)$"
)


def parse_statement(line: str) -> VarDeclStmt | AssignStmt:
    """Parse immutable (`let x = 1` / `x = 1`), mutable (`var x = 1`), and compound (`+=`, `-=`) statements."""
    s = line.strip()
    m = _DECL_RE.match(s)
    if m:
        kw, name, ty, expr = m.groups()
        return VarDeclStmt(
            name=name,
            mutable=(kw == "var"),
            type_annotation=ty,
            value_expr=expr.strip(),
        )

    m_comp = _COMPOUND_RE.match(s)
    if m_comp:
        target, op, expr = m_comp.groups()
        return AssignStmt(target=target, op=op, value_expr=expr.strip())

    m_imp = _IMPLICIT_LET_RE.match(s)
    if m_imp:
        name, ty, expr = m_imp.groups()
        return VarDeclStmt(
            name=name,
            mutable=False,
            type_annotation=ty,
            value_expr=expr.strip(),
        )

    raise SyntaxError(f"Invalid declaration or assignment statement: {line!r}")
