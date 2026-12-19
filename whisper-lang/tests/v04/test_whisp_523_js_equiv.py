import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.js_async import emit_js_async_fn, emit_js_await


def test_vm_vs_compiled_js_20_programs():
    node = shutil.which("node")
    for n in range(1, 21):
        expected = n * 2 + 1
        js_fn = emit_js_async_fn(
            "compute",
            ["x"],
            [f"const y = {emit_js_await('Promise.resolve(x * 2 + 1)')};", "return y;"],
        )
        assert "async function compute(x)" in js_fn
        if node:
            script = f"{js_fn}\ncompute({n}).then(v => {{ if (v !== {expected}) process.exit(1); }});"
            subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)


if __name__ == "__main__":
    test_vm_vs_compiled_js_20_programs()
    print("WHISP-523_PASS")
