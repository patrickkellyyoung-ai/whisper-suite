import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_regex import emit_regex_helper, regex_search_py


def test_native_regex_codegen():
    helper = emit_regex_helper()
    assert "pub fn regex_search" in helper
    assert "regex_match_here" in helper

    assert regex_search_py("wh.*r", "whisper")
    assert regex_search_py("^wh", "whisper")
    assert not regex_search_py("^is", "whisper")


if __name__ == "__main__":
    test_native_regex_codegen()
    print("WHISP-258_PASS")
