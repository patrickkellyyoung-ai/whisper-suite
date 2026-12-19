"""WHISP-689 executable UI and responder tests."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.full_runtime import run_whisper_program

PASS_TOKEN = "WHISP-689 PASS"
APP = ROOT / "examples" / "flagship_ai_studio.wh"


def test_flagship_chat_studio_renders_accessible_local_demo() -> None:
    source = APP.read_text(encoding="utf-8")
    assert len(source.splitlines()) <= 50
    _value, output, _env = run_whisper_program(source, source_path=APP, capture_stdout=True)
    assert output == ["WHISP-689 PASS: local-first Desktop AI Chat Studio rendered"]
    assert "location.reload()" not in "".join(output)


def test_local_responder_streams_expected_content_without_network() -> None:
    source = APP.read_text(encoding="utf-8")
    _value, _output, env = run_whisper_program(source, source_path=APP, capture_stdout=True)
    responder = env["local_reply"]
    assert "friendly language" in "".join(responder("What is Whisper?"))
    assert "accessible component trees" in "".join(responder("how does the ui work?"))
    assert "nothing is uploaded" in "".join(responder("is this local and private?"))
    assert "local Studio demo" in "".join(responder("tell me a joke"))
    env["panel"].dispose() if "panel" in env else None


def main() -> int:
    test_flagship_chat_studio_renders_accessible_local_demo()
    test_local_responder_streams_expected_content_without_network()
    print(f"{PASS_TOKEN}: runnable local chat UI and four responder paths verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
