import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.ranker import rank, semantic_similarity


def test_ai_ranker():
    items = ["banana smoothie recipe", "whisper compiler bytecode", "quantum physics"]
    ranked = rank("whisper compiler", items)
    assert ranked[0][0] == "whisper compiler bytecode"
    assert semantic_similarity("whisper compiler", "whisper compiler") > 0.99


if __name__ == "__main__":
    test_ai_ranker()
    print("WHISP-356_PASS")
