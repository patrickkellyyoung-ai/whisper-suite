"""APEX-129: Test Workspace files, changes & artifacts UI at ui/js/workspace.js."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WS_JS = ROOT / "ui" / "js" / "workspace.js"


def test_workspace_panel_controller() -> None:
    assert WS_JS.exists(), f"Missing {WS_JS}"
    node_script = f"""
import {{ WorkspacePanelController }} from {WS_JS.as_uri()!r};

const ws = new WorkspacePanelController();
ws.setFiles(["b.py", "a.py", "ui/index.html"]);
if (ws.filterFiles("py").length !== 2) throw new Error("Filter failed");
ws.addChange("a.py", "modified");
ws.addChange("a.py", "staged");
ws.addArtifact("Test Receipt", "receipt.json", "receipt");
const sum = ws.renderSummary();
if (sum.fileCount !== 3 || sum.changeCount !== 1 || sum.artifactCount !== 1) {{
  throw new Error("Summary mismatch: " + JSON.stringify(sum));
}}
console.log("APEX-129 PASS: WorkspacePanelController files, changes & artifacts verified.");
"""
    r = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        raise SystemExit(r.returncode)


if __name__ == "__main__":
    test_workspace_panel_controller()
