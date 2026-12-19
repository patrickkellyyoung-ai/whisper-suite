import shutil
import subprocess
from pathlib import Path


def test_command_palette():
    js_path = Path(__file__).resolve().parent.parent.parent / "ide" / "js" / "palette.js"
    assert js_path.exists(), f"Missing {js_path}"
    node = shutil.which("node")
    if node:
        script = f"""
const {{ CommandPalette }} = require({str(js_path)!r});
const pal = new CommandPalette();
let ran = false;
pal.register("run", "Run Whisper File", "Ctrl+R", () => {{ ran = true; }});
pal.register("fmt", "Format Document", "Shift+Alt+F", () => {{}});
if (pal.search("format").length !== 1) throw new Error("search failed");
if (!pal.triggerShortcut("ctrl+r") || !ran) throw new Error("shortcut failed");
console.log("NODE_OK");
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_command_palette()
    print("WHISP-620_PASS")
