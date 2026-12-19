"""WHISP-610: LSP v2 rename-symbol & quick-fix code actions."""

from __future__ import annotations

import re
from typing import Dict, List


def rename_symbol(source: str, old_name: str, new_name: str) -> Dict[str, object]:
    pattern = re.compile(rf"\b{re.escape(old_name)}\b")
    edits = []
    new_lines: List[str] = []
    for line_idx, line in enumerate(source.splitlines()):
        for m in pattern.finditer(line):
            edits.append(
                {
                    "line": line_idx,
                    "start": m.start(),
                    "end": m.end(),
                    "newText": new_name,
                }
            )
        new_lines.append(pattern.sub(new_name, line))
    return {"edits": edits, "text": "\n".join(new_lines) + ("\n" if source.endswith("\n") else "")}


def quick_fix_unused_var(source: str, var_name: str) -> str:
    return re.sub(rf"\blet\s+(mut\s+)?{re.escape(var_name)}\b", lambda m: f"let {m.group(1) or ''}_{var_name}", source)
