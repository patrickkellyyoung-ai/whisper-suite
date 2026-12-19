from pathlib import Path
import shutil
import subprocess


def test_multi_tab_editor():
    js_path = Path(__file__).resolve().parent.parent / "ide" / "js" / "editor.js"
    assert js_path.exists(), f"Missing {js_path}"
    content = js_path.read_text(encoding="utf-8")
    assert "class MultiTabEditor" in content

    node = shutil.which("node")
    if node:
        script = f"""
const {{ MultiTabEditor }} = require({str(js_path)!r});
(async () => {{
  const saved = [];
  const ed = new MultiTabEditor({{ onSave: async (p, c) => saved.push([p, c]) }});
  ed.openTab("main.wh", "v0");
  ed.openTab("lib.wh", "lib0");
  ed.edit("main.wh", "v1");
  ed.edit("main.wh", "v2");
  if (!ed.tabs.get("main.wh").dirty) throw new Error("should be dirty");
  if (!ed.undo("main.wh") || ed.tabs.get("main.wh").content !== "v1") throw new Error("undo failed");
  if (!ed.redo("main.wh") || ed.tabs.get("main.wh").content !== "v2") throw new Error("redo failed");
  await ed.save("main.wh");
  if (ed.tabs.get("main.wh").dirty) throw new Error("should be clean after save");
  if (saved.length !== 1 || saved[0][1] !== "v2") throw new Error("onSave not called");
  console.log("NODE_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_multi_tab_editor()
    print("WHISP-121_PASS")
