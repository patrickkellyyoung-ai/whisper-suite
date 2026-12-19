"""Tests for WHISP-043 (whisper_lang/sema/ownership_diag.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.sema.ownership_diag import (
    OwnershipDiagnostic,
    SourceSpan,
    render_ownership_diagnostic,
)


def test_dual_span_ownership_diagnostic() -> None:
    lines = [
        "let data = [1, 2, 3]",
        "let moved = move data",
        "print(data)",
    ]
    diag = OwnershipDiagnostic(
        code="E0382",
        message="use of moved value: `data`",
        secondary_span=SourceSpan("main.wh", line=2, col=13, length=9),
        secondary_label="value moved here",
        primary_span=SourceSpan("main.wh", line=3, col=7, length=4),
        primary_label="value used here after move",
    )
    rendered = render_ownership_diagnostic(diag, lines)
    assert "error[E0382]: use of moved value: `data`" in rendered
    assert "main.wh:2:13" in rendered
    assert "value moved here" in rendered
    assert "main.wh:3:7" in rendered
    assert "value used here after move" in rendered


if __name__ == "__main__":
    test_dual_span_ownership_diagnostic()
    print("WHISP-043 PASS: ownership_diag.py rendered dual-span diagnostic")