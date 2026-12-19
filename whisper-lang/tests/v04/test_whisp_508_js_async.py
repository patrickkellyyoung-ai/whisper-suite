import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.js_async import emit_js_async_fn, emit_js_await, emit_js_fetch_json


def test_js_async_codegen():
    fn_js = emit_js_async_fn("loadData", ["url"], [f"return {emit_js_fetch_json('url')};"])
    assert "async function loadData(url)" in fn_js
    assert "(await (await fetch(url" in fn_js
    assert emit_js_await("Promise.resolve(42)") == "(await Promise.resolve(42))"

    node = shutil.which("node")
    if node:
        script = f"""
{emit_js_async_fn("addAsync", ["a", "b"], ["return " + emit_js_await("Promise.resolve(a + b)") + ";"])}
addAsync(20, 22).then((v) => {{
  if (v !== 42) process.exit(1);
  console.log("NODE_OK");
}});
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_js_async_codegen()
    print("WHISP-508_PASS")
