from pathlib import Path
import shutil
import subprocess


def test_variable_inspector():
    js_path = Path(__file__).resolve().parent.parent / "ide" / "js" / "variables.js"
    assert js_path.exists(), f"Missing {js_path}"
    content = js_path.read_text(encoding="utf-8")
    assert "class VariableInspector" in content
    assert "refreshLocals" in content

    node = shutil.which("node")
    if node:
        script = f"""
const {{ VariableInspector }} = require({str(js_path)!r});
(async () => {{
  const bridge = {{
    async getLocals(frameId) {{
      return frameId === 0 ? [{{ name: "x", type: "i64", value: "42" }}] : [];
    }}
  }};
  const insp = new VariableInspector(bridge);
  const locals = await insp.refreshLocals(0);
  if (locals.length !== 1) throw new Error("expected 1 local");
  const v = insp.findVariable("x", 0);
  if (!v || v.value !== "42") throw new Error("findVariable failed");
  insp.clear();
  if (insp.getLocals(0).length !== 0) throw new Error("clear failed");
  console.log("NODE_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_variable_inspector()
    print("WHISP-133_PASS")
