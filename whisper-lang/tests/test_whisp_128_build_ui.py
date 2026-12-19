from pathlib import Path
import shutil
import subprocess


def test_build_toolbar():
    js_path = Path(__file__).resolve().parent.parent / "ide" / "js" / "build_ui.js"
    assert js_path.exists(), f"Missing {js_path}"
    content = js_path.read_text(encoding="utf-8")
    assert "class BuildToolbar" in content
    for action in ("run", "build", "check", "test"):
        assert f'"{action}"' in content

    node = shutil.which("node")
    if node:
        script = f"""
const {{ BuildToolbar }} = require({str(js_path)!r});
(async () => {{
  const log = [];
  const tb = new BuildToolbar(async (args) => ({{ exitCode: 0, args }}), (ev) => log.push(ev));
  for (const act of ["run", "build", "check", "test"]) {{
    const res = await tb.execute(act, "app.wh");
    if (res.exitCode !== 0 || res.args[0] !== act) throw new Error("failed " + act);
  }}
  if (log.length !== 4) throw new Error("expected 4 output events");
  console.log("NODE_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_build_toolbar()
    print("WHISP-128_PASS")
