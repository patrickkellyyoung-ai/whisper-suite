import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.prompt_registry import PromptRegistry


def test_prompt_registry_ab():
    reg = PromptRegistry()
    reg.register("summarize", "v1", "Short: {x}")
    reg.register("summarize", "v2", "Detailed concise summary: {x}")

    res = reg.ab_compare(
        "summarize",
        "v1",
        "v2",
        ["doc1", "doc2"],
        lambda tpl, _inp: 1.0 if "Detailed" in tpl else 0.5,
    )
    assert res["winner"] == "v2"
    assert res["score_b"] > res["score_a"]


if __name__ == "__main__":
    test_prompt_registry_ab()
    print("WHISP-365_PASS")
