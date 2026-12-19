from pathlib import Path
import shutil
import subprocess


def test_output_panel():
    js_path = Path(__file__).resolve().parent.parent / "ide" / "js" / "output_panel.js"
    assert js_path.exists(), f"Missing {js_path}"
    content = js_path.read_text(encoding="utf-8")
    assert "class OutputPanel" in content
    assert "recordResult" in content

    node = shutil.which("node")
    if node:
        script = f"""
const {{ OutputPanel }} = require({str(js_path)!r});
const panel = new OutputPanel();
const summary = panel.recordResult(1, "warning: unused variable x\\nok", "error: type mismatch");
if (summary.exitCode !== 1) throw new Error("exitCode mismatch");
if (summary.warnings !== 1) throw new Error("warnings mismatch");
if (summary.errors !== 1) throw new Error("errors mismatch");
panel.clear();
if (panel.entries.length !== 0 || panel.lastExitCode !== null) throw new Error("clear failed");
console.log("NODE_OK");
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_output_panel()
    print("WHISP-129_PASS")
