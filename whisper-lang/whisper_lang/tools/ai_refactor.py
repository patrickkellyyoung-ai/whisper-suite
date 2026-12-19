"""WHISP-387: AI refactor assistant (`whisper refactor <file.wh> "..."`)."""

from __future__ import annotations

import re
from typing import Callable


def refactor_source(
    source: str,
    instruction: str,
    ai_fn: Callable[[str, str], str] | None = None,
) -> str:
    if ai_fn is not None:
        return ai_fn(source, instruction)
    m = re.match(r"^\s*rename\s+([A-Za-z_][A-Za-z0-9_]*)\s+to\s+([A-Za-z_][A-Za-z0-9_]*)\s*$", instruction)
    if m:
        old_name, new_name = m.group(1), m.group(2)
        return re.sub(rf"\b{re.escape(old_name)}\b", new_name, source)
    return source
