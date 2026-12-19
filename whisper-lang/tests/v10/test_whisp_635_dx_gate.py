import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ide.server_v2 import handle_ide_command
from whisper_lang.lsp.lsp_actions import rename_symbol
from whisper_lang.lsp.lsp_v2 import WhisperLspV2
from whisper_lang.tools.linter_v2 import lint_source_v2


def test_pro_dx_and_ide_v2_gate():
    assert len(lint_source_v2("fn main() {\n    let unused = 1\n    return 0\n}\n")) >= 1
    assert len(rename_symbol("fn a() {}\n", "a", "b")["edits"]) == 1
    assert len(WhisperLspV2().complete_stdlib("std.")) >= 1
    assert handle_ide_command("doctor")["ok"] is True


if __name__ == "__main__":
    test_pro_dx_and_ide_v2_gate()
    print("WHISP-635_PASS")
