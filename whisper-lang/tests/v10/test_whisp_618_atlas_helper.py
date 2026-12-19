import shutil
import subprocess
from pathlib import Path


def test_atlas_helper():
    js_path = Path(__file__).resolve().parent.parent.parent / "ide" / "js" / "atlas_helper.js"
    assert js_path.exists(), f"Missing {js_path}"
    node = shutil.which("node")
    if node:
        script = f"""
const {{ AtlasIdeHelper }} = require({str(js_path)!r});
(async () => {{
  const helper = new AtlasIdeHelper();
  const msg = helper.explainError("E0004", "Undefined name 'x'");
  if (!msg.includes("declare with `let`")) throw new Error("explainError failed");
  const off = await helper.askAtlas("hi", null);
  if (!off.offline) throw new Error("expected offline");
  console.log("NODE_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_atlas_helper()
    print("WHISP-618_PASS")
