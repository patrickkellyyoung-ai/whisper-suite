"""WHISP-112: Test LSP go-to-definition, references & formatting."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.lsp.navigation import find_references, format_document, goto_definition


def test_lsp_navigation_and_formatting() -> None:
    uri = "file:///app.wh"
    src = "fn helper() -> int:  \n    return 1\n\nfn main() -> int:\n    return helper()\n"

    loc = goto_definition(uri, src, "helper")
    assert loc is not None and loc.line == 1 and loc.col == 4

    refs = find_references(uri, src, "helper")
    assert len(refs) == 2 and refs[0].line == 1 and refs[1].line == 5

    formatted = format_document(src)
    assert "  \n" not in formatted and formatted.endswith("\n")


if __name__ == "__main__":
    test_lsp_navigation_and_formatting()
    print("WHISP-112 PASS: LSP definition, references, and formatting verified.")
