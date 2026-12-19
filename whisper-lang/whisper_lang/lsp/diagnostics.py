"""WHISP-110: LSP live syntax & semantic diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from whisper_lang.sema.pipeline import check_project
from whisper_lang.tools.linter import lint_source


@dataclass(frozen=True)
class LspDiagnostic:
    uri: str
    severity: int  # 1 = Error, 2 = Warning
    message: str


def publish_diagnostics(uri: str, source: str) -> List[LspDiagnostic]:
    """Publish real-time compiler & lint diagnostics on document edit."""
    diags: List[LspDiagnostic] = []
    res = check_project({uri: source})
    for msg in res.diagnostics:
        diags.append(LspDiagnostic(uri=uri, severity=1, message=msg))

    if res.ok:
        for lf in lint_source(source):
            diags.append(LspDiagnostic(uri=uri, severity=2, message=f"[{lf.rule}] line {lf.line}: {lf.message}"))

    return diags
