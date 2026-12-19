from pathlib import Path
import shutil
import subprocess


def test_project_wizard():
    js_path = Path(__file__).resolve().parent.parent / "ide" / "js" / "wizard.js"
    assert js_path.exists(), f"Missing {js_path}"
    content = js_path.read_text(encoding="utf-8")
    assert "class ProjectWizard" in content
    assert '"new"' in content

    node = shutil.which("node")
    if node:
        script = f"""
const {{ ProjectWizard }} = require({str(js_path)!r});
(async () => {{
  const calls = [];
  const wiz = new ProjectWizard(async (args) => {{ calls.push(args); return {{ ok: true, args }}; }});
  const res = await wiz.createProject({{ name: "my_app", template: "library", targetDir: "/tmp/ws" }});
  if (!res.ok) throw new Error("createProject failed");
  if (calls[0][0] !== "new" || calls[0][1] !== "my_app" || calls[0][3] !== "library") {{
    throw new Error("unexpected args: " + JSON.stringify(calls[0]));
  }}
  console.log("NODE_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_project_wizard()
    print("WHISP-127_PASS")
