import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.cmd_js import build_js_target, run_cmd_js


def test_cmd_js_targets():
    us = build_js_target("fn main() {}", target="userscript", name="Demo")
    assert "==UserScript==" in us["content"] and us["filename"].endswith(".user.js")

    bm = build_js_target("fn main() {}", target="bookmarklet", name="Demo")
    assert bm["content"].startswith("javascript:")

    ext = build_js_target("fn main() {}", target="ext", name="Demo")
    assert json.loads(ext["content"])["manifest_version"] == 3

    with tempfile.TemporaryDirectory() as tmp:
        wh = Path(tmp) / "app.wh"
        wh.write_text("fn main() {}", encoding="utf-8")
        out = run_cmd_js(wh, target="js", out_dir=tmp)
        assert out.exists() and out.name == "app.js"


if __name__ == "__main__":
    test_cmd_js_targets()
    print("WHISP-532_PASS")
