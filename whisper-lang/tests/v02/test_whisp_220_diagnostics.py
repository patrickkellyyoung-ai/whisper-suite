"""WHISP-220: Tests for Rust-style rich diagnostics & fuzzy fix-it hints."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.diagnostics.pretty import Diagnostic, format_diagnostic, suggest_identifier


def test_caret_placement_and_error_code() -> None:
    src = "let total = 10\nlet ans = totl + 1\n"
    suggestion = suggest_identifier("totl", ["total", "count", "index"])
    assert suggestion == "total", suggestion

    diag = Diagnostic(
        code="W001",
        message="undefined identifier 'totl'",
        line=2,
        column=11,
        length=4,
        hint=f"did you mean '{suggestion}'?",
    )
    rendered = format_diagnostic(src, diag, filename="main.wh")
    assert "error[W001]: undefined identifier 'totl'" in rendered
    assert "--> main.wh:2:11" in rendered
    assert "2 | let ans = totl + 1" in rendered
    assert " |           ^^^^" in rendered
    assert "help: did you mean 'total'?" in rendered


def test_no_suggestion_when_unrelated() -> None:
    assert suggest_identifier("zzzzzz", ["total", "count"]) is None


def main() -> int:
    test_caret_placement_and_error_code()
    test_no_suggestion_when_unrelated()
    print("WHISP-220 PASS: Rust-style diagnostics, caret placement & fuzzy hints verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
