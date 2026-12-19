import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.wasm_web_glue import generate_wasm_html_runner, generate_wasm_js_glue


def test_wasm_web_glue():
    js = generate_wasm_js_glue("demo.wasm")
    assert "WebAssembly.instantiate" in js and 'demo.wasm' in js
    doc = generate_wasm_html_runner("Demo WASM", "./demo.js")
    assert "<!DOCTYPE html>" in doc and "runWhisperWasm()" in doc


if __name__ == "__main__":
    test_wasm_web_glue()
    print("WHISP-638_PASS")
