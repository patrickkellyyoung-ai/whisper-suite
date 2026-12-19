import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_ask import (
    build_atlas_ask_payload,
    emit_native_ask_call,
    emit_native_ask_helper,
)


def test_native_ask_codegen():
    helper = emit_native_ask_helper()
    assert "pub fn native_ask" in helper
    assert "POST /v1/ask HTTP/1.1" in helper
    assert emit_native_ask_call('"hi"') == 'native_ask("127.0.0.1:8787", "hi")'
    payload = json.loads(build_atlas_ask_payload("hello"))
    assert payload == {"prompt": "hello", "model": "atlas-default"}


if __name__ == "__main__":
    test_native_ask_codegen()
    print("WHISP-372_PASS")
