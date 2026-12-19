import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.summarize import chunk_text, summarize


def test_ai_summarize_map_reduce():
    doc = ("alpha beta gamma. " * 20) + "\n" + ("delta epsilon. " * 20)
    chunks = chunk_text(doc, max_chars=120)
    assert len(chunks) > 1

    calls = []

    def fake_sum(chunk: str) -> str:
        calls.append(len(chunk))
        return f"sum({len(chunk)})"

    out = summarize(doc, summarizer=fake_sum, max_chunk_chars=120)
    assert out.startswith("sum(")
    assert len(calls) == len(chunks) + 1


if __name__ == "__main__":
    test_ai_summarize_map_reduce()
    print("WHISP-355_PASS")
