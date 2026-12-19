import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.embed_runtime import EmbedRuntime, cosine_similarity


def test_embed_runtime():
    rt = EmbedRuntime(dims=32)
    v1 = rt.embed("whisper programming language")
    v2 = rt.embed("whisper programming language")
    v3 = rt.embed("unrelated quantum bananas")
    assert len(v1) == 32
    assert abs(cosine_similarity(v1, v2) - 1.0) < 1e-9
    assert cosine_similarity(v1, v3) < 0.99


if __name__ == "__main__":
    test_embed_runtime()
    print("WHISP-345_PASS")
