import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.chat_session import ChatSession


def test_chat_session():
    session = ChatSession(system_persona="sys", max_tokens=40)
    r1 = session.send("hello")
    assert r1 == "echo:hello"
    r2 = session.send("world " * 20)
    assert r2.startswith("echo:")
    total_tokens = sum(m.approx_tokens() for m in session.history)
    assert total_tokens <= 40


if __name__ == "__main__":
    test_chat_session()
    print("WHISP-348_PASS")
