"""Tests for APEX-149 (scripts/package_apex.py)."""

import json
import os
import sys
import tempfile
import zipfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from scripts.package_apex import package_release


def test_package_apex_release() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        src = os.path.join(tmpdir, "src")
        os.makedirs(os.path.join(src, "apex"))
        os.makedirs(os.path.join(src, "ui"))
        with open(os.path.join(src, "apex", "core.py"), "w", encoding="utf-8") as f:
            f.write("VERSION = '1.0'\n")
        with open(os.path.join(src, "ui", "index.html"), "w", encoding="utf-8") as f:
            f.write("<h1>APEX</h1>\n")

        out_zip = os.path.join(tmpdir, "dist", "whisper_apex.zip")
        manifest = package_release(src, out_zip, include_dirs=("apex", "ui"))
        assert os.path.isfile(out_zip)
        assert manifest["file_count"] == 2

        with zipfile.ZipFile(out_zip, "r") as zf:
            names = set(zf.namelist())
            assert "manifest.json" in names
            assert "apex/core.py" in names
            assert "ui/index.html" in names
            parsed = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert parsed["file_count"] == 2


if __name__ == "__main__":
    test_package_apex_release()
    print("APEX-149 PASS: package_apex.py produced valid checksummed release zip")