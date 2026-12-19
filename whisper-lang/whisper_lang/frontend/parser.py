"""WHISP-024: Unified Whisper recursive-descent + Pratt parser."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, List, Optional

from whisper_lang.frontend.stmt_parser import AssignStmt, VarDeclStmt, parse_statement
from whisper_lang.frontend.struct_parser import StructDecl, parse_struct_and_impl


@dataclass(frozen=True)
class ReturnStmt:
    expr: str


@dataclass(frozen=True)
class FnDef:
    name: str
    params: List[str]
    return_type: Optional[str]
    body: List[Any]


@dataclass(frozen=True)
class ImportStmt:
    module: str
    names: tuple[str, ...] = ()
    alias: Optional[str] = None


@dataclass(frozen=True)
class ExprStmt:
    expr: str


@dataclass
class ModuleAST:
    structs: List[StructDecl] = field(default_factory=list)
    functions: List[FnDef] = field(default_factory=list)
    statements: List[Any] = field(default_factory=list)


_FN_RE = re.compile(
    r"^fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)(?:\s*->\s*([A-Za-z_][A-Za-z0-9_\[\]]*))?\s*:\s*$"
)
_IMPORT_RE = re.compile(r"^import\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?$")
_FROM_IMPORT_RE = re.compile(r"^from\s+([A-Za-z_][A-Za-z0-9_]*)\s+import\s+([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)$")


def _parse_import(line: str) -> Optional[ImportStmt]:
    match = _IMPORT_RE.match(line)
    if match:
        return ImportStmt(match.group(1), alias=match.group(2))
    match = _FROM_IMPORT_RE.match(line)
    if match:
        return ImportStmt(match.group(1), tuple(x.strip() for x in match.group(2).split(",")))
    if line.startswith("import ") or line.startswith("from "):
        raise SyntaxError(f"Invalid import statement: {line!r}")
    return None


def parse_program(source: str) -> ModuleAST:
    """Parse a complete multi-function `.wh` program into a `ModuleAST`."""
    mod = ModuleAST()
    lines = source.splitlines()
    i = 0
    n = len(lines)

    while i < n:
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        if stripped.startswith("type ") or stripped.startswith("impl "):
            block_lines = [lines[i]]
            i += 1
            while i < n and (lines[i].startswith("    ") or lines[i].startswith("\t") or not lines[i].strip()):
                block_lines.append(lines[i])
                i += 1
            parsed = parse_struct_and_impl("\n".join(block_lines))
            mod.structs.extend(parsed.values())
            continue

        m_fn = _FN_RE.match(stripped)
        if m_fn:
            fn_name, params_raw, ret_ty = m_fn.groups()
            params = [p.strip() for p in params_raw.split(",") if p.strip()]
            body: List[Any] = []
            i += 1
            while i < n and (lines[i].startswith("    ") or lines[i].startswith("\t") or not lines[i].strip()):
                b_line = lines[i].strip()
                if b_line and not b_line.startswith("#"):
                    imported = _parse_import(b_line)
                    if imported is not None:
                        body.append(imported)
                    elif b_line.startswith("return "):
                        body.append(ReturnStmt(expr=b_line[7:].strip()))
                    else:
                        try:
                            body.append(parse_statement(b_line))
                        except SyntaxError:
                            if not b_line.endswith(")"):
                                raise
                            body.append(ExprStmt(b_line))
                i += 1
            mod.functions.append(FnDef(name=fn_name, params=params, return_type=ret_ty, body=body))
            continue

        imported = _parse_import(stripped)
        if imported is not None:
            mod.statements.append(imported)
        else:
            mod.statements.append(parse_statement(stripped))
        i += 1

    return mod
