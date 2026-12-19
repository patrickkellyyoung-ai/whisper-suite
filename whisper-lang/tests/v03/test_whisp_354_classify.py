import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.classify import classify


def test_ai_classify():
    res = classify("this bug is urgent and critical", ["low", "urgent", "feature"])
    assert res["label"] == "urgent"
    assert res["scores"]["urgent"] > res["scores"]["low"]


if __name__ == "__main__":
    test_ai_classify()
    print("WHISP-354_PASS")
