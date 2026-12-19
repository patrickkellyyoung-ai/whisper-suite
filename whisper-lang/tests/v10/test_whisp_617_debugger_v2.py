import shutil
import subprocess
from pathlib import Path


def test_debugger_v2():
    js_path = Path(__file__).resolve().parent.parent.parent / "ide" / "js" / "debugger_v2.js"
    assert js_path.exists(), f"Missing {js_path}"
    node = shutil.which("node")
    if node:
        script = f"""
const {{ VisualDebuggerV2 }} = require({str(js_path)!r});
const dbg = new VisualDebuggerV2();
if (!dbg.toggleBreakpoint("main.wh", 10)) throw new Error("bp add failed");
dbg.addWatch("x + 1");
dbg.pauseAt([{{ fn: "main", line: 10 }}]);
if (!dbg.paused || dbg.callStack.length !== 1) throw new Error("pauseAt failed");
dbg.resume();
if (dbg.paused) throw new Error("resume failed");
console.log("NODE_OK");
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_debugger_v2()
    print("WHISP-617_PASS")
