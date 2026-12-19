"""WHISP-603: Smart `whisper lint` v2 (unused vars, unreachable code, shadowing)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class LintWarning:
    line: int
    code: str
    message: str


def lint_source_v2(source: str) -> List[LintWarning]:
    warnings: List[LintWarning] = []
    lines = source.splitlines()
    declared: Dict[str, int] = {}
    used: set[str] = set()
    returned_in_block = False

    let_re = re.compile(r"^\s*let\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$")
    ident_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")

    for idx, raw in enumerate(lines, start=1):
        code = raw.split("//", 1)[0].strip()
        if not code:
            continue
        if code == "}":
            returned_in_block = False
            continue
        if returned_in_block:
            warnings.append(LintWarning(idx, "W0002", "Unreachable code after return"))
            continue
        if m := let_re.match(code):
            var_name, rhs = m.group(1), m.group(2)
            if var_name in declared:
                warnings.append(LintWarning(idx, "W0003", f"Variable '{var_name}' shadows an earlier binding"))
            declared[var_name] = idx
            for im in ident_re.finditer(rhs):
                used.add(im.group(1))
        else:
            for im in ident_re.finditer(code):
                used.add(im.group(1))
            if code.startswith("return "):
                returned_in_block = True

    for var_name, decl_line in declared.items():
        if not var_name.startswith("_") and var_name not in used:
            warnings.append(LintWarning(decl_line, "W0001", f"Unused variable '{var_name}'"))

    return sorted(warnings, key=lambda w: (w.line, w.code))
