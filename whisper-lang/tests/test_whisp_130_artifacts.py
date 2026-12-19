from pathlib import Path
import shutil
import subprocess


def test_artifact_explorer():
    js_path = Path(__file__).resolve().parent.parent / "ide" / "js" / "artifacts.js"
    assert js_path.exists(), f"Missing {js_path}"
    content = js_path.read_text(encoding="utf-8")
    assert "class ArtifactExplorer" in content

    node = shutil.which("node")
    if node:
        script = f"""
const {{ ArtifactExplorer }} = require({str(js_path)!r});
const exp = new ArtifactExplorer();
exp.setArtifacts([
  {{ name: "app.exe", path: "target/app.exe", kind: "binary", sizeBytes: 1024, sha256: "abc" }},
  {{ name: "app.whpkg", path: "target/app.whpkg", kind: "package", sizeBytes: 512, sha256: "def" }}
]);
if (exp.filterByKind("binary").length !== 1) throw new Error("filterByKind failed");
if (exp.totalSizeBytes() !== 1536) throw new Error("totalSizeBytes failed");
if (!exp.findByName("app.whpkg")) throw new Error("findByName failed");
console.log("NODE_OK");
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_artifact_explorer()
    print("WHISP-130_PASS")
