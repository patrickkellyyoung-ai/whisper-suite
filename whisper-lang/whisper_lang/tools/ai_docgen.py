"""WHISP-386: AI docstring writer (`whisper doc --ai <file.wh>`)."""

from __future__ import annotations

import re
from typing import List


def add_doc_comments(source: str) -> str:
    fn_re = re.compile(r"^(\s*)(?:pub\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)")
    lines = source.splitlines()
    out: List[str] = []
    for idx, line in enumerate(lines):
        m = fn_re.match(line)
        if m:
            indent, name, params = m.group(1), m.group(2), m.group(3).strip()
            prev = lines[idx - 1].strip() if idx > 0 else ""
            if not prev.startswith("///"):
                param_desc = params if params else "none"
                out.append(f"{indent}/// Function `{name}` (params: {param_desc}).")
        out.append(line)
    return "\n".join(out).rstrip() + "\n"
