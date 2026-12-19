from pathlib import Path
import shutil
import subprocess


def test_workspace_manager():
    js_path = Path(__file__).resolve().parent.parent / "ide" / "js" / "workspace.js"
    assert js_path.exists(), f"Missing {js_path}"
    content = js_path.read_text(encoding="utf-8")
    assert "class WorkspaceManager" in content
    assert "openWorkspace" in content
    assert "switchWorkspace" in content

    node = shutil.which("node")
    if node:
        script = f"""
const {{ WorkspaceManager }} = require({str(js_path)!r});
const events = [];
const mgr = new WorkspaceManager({{ onChange: (e) => events.push(e) }});
mgr.openWorkspace("ws1", "/proj/a", [{{ path: "main.wh", content: "fn main() {{}}" }}]);
mgr.openWorkspace("ws2", "/proj/b", ["lib.wh"]);
const switched = mgr.switchWorkspace("ws1");
if (switched.id !== "ws1") throw new Error("switch failed");
mgr.updateFileContent("main.wh", "fn main() -> i64 {{ return 1 }}");
const active = mgr.getActiveWorkspace();
if (!active.files.get("main.wh").dirty) throw new Error("dirty flag not set");
if (mgr.listWorkspaces().length !== 2) throw new Error("listWorkspaces count mismatch");
console.log("NODE_OK");
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_workspace_manager()
    print("WHISP-117_PASS")
