import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.provider_router import ProviderRouter


def test_provider_router():
    router = ProviderRouter()
    cfg, model = router.route()
    assert cfg.name == "atlas" and model == "atlas-default"

    cfg2, model2 = router.route("ollama:qwen2.5-coder")
    assert cfg2.name == "ollama" and model2 == "qwen2.5-coder"

    cfg3, model3 = router.route("llamacpp")
    assert cfg3.name == "llamacpp" and cfg3.api_style == "openai"


if __name__ == "__main__":
    test_provider_router()
    print("WHISP-344_PASS")
