import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.ai_docgen import add_doc_comments


def test_ai_docgen():
    src = "fn add(a: i64, b: i64) -> i64 {\n    return a + b\n}\n"
    documented = add_doc_comments(src)
    assert "/// Function `add` (params: a: i64, b: i64)." in documented


if __name__ == "__main__":
    test_ai_docgen()
    print("WHISP-386_PASS")
