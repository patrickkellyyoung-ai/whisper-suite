import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.rag_helper import rag_answer


def test_rag_answer():
    docs = [
        "Whisper Lang compiles to native executables and bytecode.",
        "Bananas are yellow tropical fruits.",
        "Whisper Lang supports citation-grounded RAG pipelines.",
    ]
    res = rag_answer("Whisper Lang native executables", docs, top_k=2)
    assert len(res.citations) == 2
    assert res.citations[0]["index"] in (0, 2)
    assert "[0]" in res.answer or "[2]" in res.answer


if __name__ == "__main__":
    test_rag_answer()
    print("WHISP-369_PASS")
