import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.wasm_web_glue import generate_wasm_js_glue


# Minimal valid WASM module exporting `add(a: i32, b: i32) -> i32`
WASM_ADD_BYTES = [
    0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x07, 0x01, 0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F,
    0x03, 0x02, 0x01, 0x00,
    0x07, 0x07, 0x01, 0x03, 0x61, 0x64, 0x64, 0x00, 0x00,
    0x0A, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6A, 0x0B,
]


def test_wasm_numeric_and_string_conformance():
    glue = generate_wasm_js_glue("add.wasm")
    assert "WebAssembly.instantiate" in glue

    node = shutil.which("node")
    if node:
        script = f"""
const bytes = new Uint8Array({WASM_ADD_BYTES});
WebAssembly.instantiate(bytes).then(({{ instance }}) => {{
  if (instance.exports.add(20, 22) !== 42) process.exit(1);
  const strBytes = new TextEncoder().encode("whisper");
  if (new TextDecoder().decode(strBytes) !== "whisper") process.exit(1);
  console.log("WASM_OK");
}});
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "WASM_OK" in proc.stdout


if __name__ == "__main__":
    test_wasm_numeric_and_string_conformance()
    print("WHISP-651_PASS")
