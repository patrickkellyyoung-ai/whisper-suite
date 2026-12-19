import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ide.server_v2 import handle_ide_command


def test_ide_v2_full_workflow_e2e():
    assert handle_ide_command("doctor")["ok"] is True
    assert handle_ide_command("run", "fn main() {\n    return 0\n}\n")["ok"] is True
    assert not handle_ide_command("run", "fn main() {\n    return missing\n}\n")["ok"]

    node = shutil.which("node")
    if node:
        dbg_js = ROOT / "ide" / "js" / "debugger_v2.js"
        pal_js = ROOT / "ide" / "js" / "palette.js"
        script = f"""
const {{ VisualDebuggerV2 }} = require({str(dbg_js)!r});
const {{ CommandPalette }} = require({str(pal_js)!r});
const dbg = new VisualDebuggerV2();
const pal = new CommandPalette();
pal.register("dbg.bp", "Toggle Breakpoint", "F9", () => dbg.toggleBreakpoint("main.wh", 1));
if (!pal.triggerShortcut("F9")) process.exit(1);
if (!dbg.breakpoints.get("main.wh").has(1)) process.exit(1);
console.log("E2E_OK");
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "E2E_OK" in proc.stdout


if __name__ == "__main__":
    test_ide_v2_full_workflow_e2e()
    print("WHISP-632_PASS")
