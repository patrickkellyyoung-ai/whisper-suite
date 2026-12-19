"""WHISP-066: Debug info & source-line mapping for native builds."""

from __future__ import annotations

from typing import Dict, List


def emit_line_directive(line_no: int, source_file: str) -> str:
    escaped = source_file.replace("\\", "/")
    return f'#line {line_no} "{escaped}"'


def compiler_flags(profile: str = "debug") -> List[str]:
    p = profile.strip().lower()
    if p == "debug":
        return ["-g", "-O0", "-DWHISP_DEBUG=1"]
    if p == "release":
        return ["-O3", "-DNDEBUG", "-DWHISP_RELEASE=1"]
    raise ValueError(f"Unknown build profile: {profile}")


def annotate_c_source(c_lines: List[str], source_file: str, line_map: Dict[int, int]) -> str:
    """Insert `#line` directives into generated C source for debugger symbol mapping."""
    out: List[str] = []
    for idx, line in enumerate(c_lines):
        if idx in line_map:
            out.append(emit_line_directive(line_map[idx], source_file))
        out.append(line)
    return "\n".join(out)
