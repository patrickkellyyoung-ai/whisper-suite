"""WHISP-502 executable ATLAS AI chat demo acceptance tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.full_runtime import run_whisper_program


DEMO = ROOT / "examples" / "web_ai_chat.wh"


def test_demo_is_25_lines_and_executes_in_full_whisper_runtime():
    source = DEMO.read_text(encoding="utf-8")
    assert len(source.splitlines()) == 25
    _ret, output, _env = run_whisper_program(source, source_path=DEMO, capture_stdout=True)
    rendered = "\n".join(output)
    assert output[0] == "WHISP_502_ATLAS_CHAT_PASS"
    assert "<!DOCTYPE html>" in rendered and "Whisper ATLAS Chat" in rendered
    assert 'id="atlas-model"' in rendered and 'id="atlas-log"' in rendered
    assert 'fetch(BASE + "/api/models")' in rendered
    assert 'fetch(BASE + "/v1/chat/completions"' in rendered
    assert "getReader()" in rendered and "textContent" in rendered
    assert ".innerHTML" not in rendered


def main() -> int:
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if code == 0:
        print("WHISP_502_WEB_AI_CHAT_TESTS_PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
