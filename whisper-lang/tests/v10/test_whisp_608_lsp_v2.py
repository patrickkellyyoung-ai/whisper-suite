import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.lsp.lsp_v2 import WhisperLspV2


def test_lsp_v2():
    lsp = WhisperLspV2()
    diags = lsp.diagnostics("fn main() {\n    return missing_var\n}\n")
    assert len(diags) >= 1 and diags[0]["code"] == "E0004"

    comps = lsp.complete_stdlib("std.assert")
    assert any(c["label"] == "std.assert_lib" for c in comps)

    doc = lsp.hover("std.assert_lib")
    assert doc is not None and "WHISP-094" in doc


if __name__ == "__main__":
    test_lsp_v2()
    print("WHISP-608_PASS")
