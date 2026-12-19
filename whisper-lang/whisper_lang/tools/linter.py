"""WHISP-106: Standalone linter (`whisper lint`)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class LintFinding:
    rule: str
    line: int
    message: str


_DECL_RE = re.compile(r"^\s*(?:let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=.*$")


def lint_source(source: str) -> List[LintFinding]:
    """Detect unused variables, unreachable code, suspicious shadowing, and redundant expressions."""
    findings: List[LintFinding] = []
    lines = source.splitlines()
    declared: Dict[str, int] = {}
    used: set[str] = set()
    saw_return = False

    for idx, raw in enumerate(lines, start=1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue

        if s.startswith("fn "):
            saw_return = False
            declared.clear()
            continue

        if saw_return and (raw.startswith("    ") or raw.startswith("\t")):
            findings.append(LintFinding("unreachable-code", idx, "Code after return is unreachable"))
            continue

        m = _DECL_RE.match(raw)
        if m:
            name = m.group(1)
            if name in declared:
                findings.append(LintFinding("shadowing", idx, f"Variable '{name}' shadows earlier binding on line {declared[name]}"))
            declared[name] = idx
        else:
            for name in list(declared.keys()):
                if re.search(rf"\b{re.escape(name)}\b", s):
                    used.add(name)

        if re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*==\s*\1\b", s) or re.search(r"\+\s*0\b", s):
            findings.append(LintFinding("redundant-expr", idx, f"Redundant expression in: {s}"))

        if s.startswith("return "):
            saw_return = True

    for name, line_no in declared.items():
        if name not in used and not name.startswith("_"):
            findings.append(LintFinding("unused-var", line_no, f"Unused variable '{name}'"))

    return findings
