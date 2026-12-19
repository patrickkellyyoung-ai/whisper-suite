import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.app_zipper import package_app_zip


def test_app_zipper():
    with tempfile.TemporaryDirectory() as tmp:
        app_wh = Path(tmp) / "main.wh"
        app_wh.write_text("fn main() { return 0 }\n", encoding="utf-8")
        out_zip = Path(tmp) / "dist" / "app.zip"
        package_app_zip(out_zip, [app_wh], app_name="demo", version="1.0.0")
        assert out_zip.exists()
        with zipfile.ZipFile(out_zip, "r") as zf:
            names = zf.namelist()
            assert "main.wh" in names
            assert "whisper_manifest.json" in names
            manifest = json.loads(zf.read("whisper_manifest.json").decode("utf-8"))
            assert manifest["app"] == "demo" and len(manifest["files"]) == 1


if __name__ == "__main__":
    test_app_zipper()
    print("WHISP-643_PASS")
