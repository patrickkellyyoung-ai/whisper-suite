import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.ai_policy import AiBudgetExceededError, AiPolicy


def test_ai_policy():
    pol = AiPolicy(no_ai=False, max_calls=2)
    pol.check_and_consume()
    pol.check_and_consume()
    try:
        pol.check_and_consume()
        assert False, "Expected AiBudgetExceededError"
    except AiBudgetExceededError:
        pass

    opt_out = AiPolicy(no_ai=True)
    try:
        opt_out.check_and_consume()
        assert False, "Expected AiBudgetExceededError for --no-ai"
    except AiBudgetExceededError:
        pass


if __name__ == "__main__":
    test_ai_policy()
    print("WHISP-393_PASS")
