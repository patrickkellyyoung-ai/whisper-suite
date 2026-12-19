import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.ask_runtime import AskRuntime


def test_ask_runtime():
    rt = AskRuntime(handler=lambda prompt, opts: f"reply:{prompt}:{opts.get('temp', 0)}")
    res = rt.ask("summarize", temp=0.2)
    assert res.ok and res.text == "reply:summarize:0.2"

    empty = rt.ask("   ")
    assert not empty.ok and empty.error == "Empty prompt"

    unconfigured = AskRuntime()
    res_off = unconfigured.ask("hello")
    assert not res_off.ok and "No AI provider" in (res_off.error or "")


if __name__ == "__main__":
    test_ask_runtime()
    print("WHISP-341_PASS")
