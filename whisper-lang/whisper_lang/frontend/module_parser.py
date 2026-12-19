"""Module parser for Whisper (.wh) — parses import, from..import, pub visibility, and pyimport declarations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from whisper_lang.frontend.stmt_parser import parse_statement


@dataclass
class ModuleAST:
    structs: List[Any] = field(default_factory=list)
    functions: List[Any] = field(default_factory=list)
    statements: List[Any] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    from_imports: List[Dict[str, str]] = field(default_factory=list)
    pub_visibility: Dict[str, bool] = field(default_factory=dict)
    pyimports: List[str] = field(default_factory=list)


def _is_pub(line: str) -> bool:
    """Return True if the statement has pub visibility."""
    return line.strip().startswith("pub ")


def _strip_pub(line: str) -> str:
    """Remove the 'pub' prefix from a line."""
    return line.strip()[4:].strip()


def parse_module(source: str) -> ModuleAST:
    """Parse a complete .wh module into a ModuleAST."""
    mod = ModuleAST()
    lines = source.splitlines()
    i = 0
    n = len(lines)

    while i < n:
        stripped = lines[i].strip()

        # Skip blank lines and comments
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        # pub struct / pub impl
        if _is_pub(stripped):
            clean = _strip_pub(stripped)
            # Handle pub struct/impl blocks
            block_lines = [clean]
            i += 1
            while i < n and (lines[i].startswith("    ") or lines[i].startswith("\t") or not lines[i].strip()):
                block_lines.append(lines[i])
                i += 1
            # Parse as struct/impl
            parsed = parse_struct_and_impl("\n".join(block_lines))
            if isinstance(parsed, dict):
                mod.structs.extend(parsed.values())
            continue

        # import "mod"
        m_import = re.match(r'^\s*import\s+"([^"]+)"', stripped)
        if m_import:
            mod.imports.append(m_import.group(1))
            i += 1
            continue

        # from "mod" import "name"
        m_from = re.match(r'^\s*from\s+"([^"]+)"\s+import\s+"([^"]+)"', stripped)
        if m_from:
            mod.from_imports.append({"module": m_from.group(1), "name": m_from.group(2)})
            i += 1
            continue

        # pyimport module [as alias]
        m_pyimport = re.match(r'^\s*pyimport\s+"([^"]+)"(?:\s+as\s+"([^"]+)")?', stripped)
        if m_pyimport:
            mod.pyimports.append(m_pyimport.group(1))
            if m_pyimport.group(2):
                mod.pyimports[-1] += f' as {m_pyimport.group(2)}'
            i += 1
            continue

        # Regular statement
        stmt_line = _strip_pub(stripped) if _is_pub(stripped) else stripped
        mod.statements.append(parse_statement(stmt_line))
        i += 1

    return mod


def parse_struct_and_impl(source: str) -> Dict[str, Any]:
    """Parse a struct or impl block (simplified)."""
    # Placeholder: return empty dict for now
    return {}


__all__ = ["ModuleAST", "parse_module", "parse_struct_and_impl"]
