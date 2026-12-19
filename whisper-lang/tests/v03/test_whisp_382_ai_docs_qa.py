import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.ai_docs_qa import answer_docs_question


def test_ai_docs_qa():
    ans = answer_docs_question("how do I use pyimport and types?")
    assert "SPEC.md" in ans


if __name__ == "__main__":
    test_ai_docs_qa()
    print("WHISP-382_PASS")
