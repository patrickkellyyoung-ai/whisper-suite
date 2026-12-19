from pathlib import Path
import shutil
import subprocess


def test_breakpoint_gutter():
    js_path = Path(__file__).resolve().parent.parent / "ide" / "js" / "breakpoints.js"
    assert js_path.exists(), f"Missing {js_path}"
    content = js_path.read_text(encoding="utf-8")
    assert "class BreakpointGutter" in content
    assert "syncBreakpoints" in content

    node = shutil.which("node")
    if node:
        script = f"""
const {{ BreakpointGutter }} = require({str(js_path)!r});
(async () => {{
  const synced = [];
  const gutter = new BreakpointGutter({{ syncBreakpoints: async (f, lines) => synced.push([f, lines]) }});
  const added1 = await gutter.toggle("main.wh", 12);
  const added2 = await gutter.toggle("main.wh", 4);
  if (!added1 || !added2) throw new Error("expected breakpoints to be added");
  if (JSON.stringify(gutter.getForFile("main.wh")) !== "[4,12]") throw new Error("sorted lines mismatch");
  const removed = await gutter.toggle("main.wh", 12);
  if (removed !== false) throw new Error("expected toggle off to return false");
  if (synced.length !== 3) throw new Error("expected 3 sync calls");
  console.log("NODE_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_breakpoint_gutter()
    print("WHISP-131_PASS")
