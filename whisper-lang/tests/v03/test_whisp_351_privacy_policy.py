import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.privacy_policy import PrivacyViolationError, execute_with_fallback


def test_privacy_policy_and_fallback():
    called = []

    def invoker(spec: str) -> str:
        called.append(spec)
        if spec == "ollama:bad":
            raise RuntimeError("offline")
        return f"ok:{spec}"

    chosen, out = execute_with_fallback(
        ["openai:gpt-4o", "ollama:bad", "llamacpp:local"],
        invoker,
        privacy="local",
    )
    assert chosen == "llamacpp:local"
    assert out == "ok:llamacpp:local"
    assert "openai:gpt-4o" not in called

    try:
        execute_with_fallback(["openai:gpt-4o"], invoker, privacy="local")
        assert False, "Expected PrivacyViolationError"
    except PrivacyViolationError:
        pass


if __name__ == "__main__":
    test_privacy_policy_and_fallback()
    print("WHISP-351_PASS")
