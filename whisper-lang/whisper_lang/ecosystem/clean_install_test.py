"""WHISP2-144-R2 acceptance: clean-machine cold-install & bootstrap verification.

Run: python clean_install_test.py
"""
from __future__ import annotations

import importlib.util
import sys
import tarfile
import tempfile
import subprocess
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOD_PATH = HERE / "unix_installer.py"
_spec = importlib.util.spec_from_file_location("unix_installer_under_test", MOD_PATH)
unix_installer = importlib.util.module_from_spec(_spec)
sys.modules["unix_installer_under_test"] = unix_installer
_spec.loader.exec_module(unix_installer)


def test_tarball_contains_package_and_no_pycache():
    outer_root = HERE.parent.parent.parent  # .../whisper_lang (repo root)
    with tempfile.TemporaryDirectory() as td:
        tarball = unix_installer.build_release_tarball(dest=Path(td), version="0.1.0", root=outer_root)
        assert tarball.is_file()
        with tarfile.open(tarball, "r:gz") as tar:
            names = tar.getnames()
        assert any(n.startswith("whisper_lang/") and n.endswith("__init__.py") for n in names)
        assert not any("__pycache__" in n for n in names)


def test_cold_install_bootstrap():
    """Extract the release tarball into a clean prefix and import the package."""
    outer_root = HERE.parent.parent.parent
    with tempfile.TemporaryDirectory() as td:
        tarball = unix_installer.build_release_tarball(dest=Path(td), version="0.1.0", root=outer_root)
        prefix = Path(td) / "prefix"
        prefix.mkdir()
        with tarfile.open(tarball, "r:gz") as tar:
            tar.extractall(prefix, filter="data")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(prefix)
        code = "import whisper_lang; print(whisper_lang.__version__)"
        proc = subprocess.run([sys.executable, "-c", code], env=env,
                              capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, proc.stderr
        assert "0.1.0" in proc.stdout


def test_installer_render_contents():
    text = unix_installer.render_installer(
        version="0.1.0", url="https://example/whisper_lang-0.1.0.tar.gz")
    assert "curl -fsSL" in text
    assert "tar -xzf" in text
    assert "mkdir -p" in text


def main() -> int:
    for name in ("test_tarball_contains_package_and_no_pycache",
                  "test_cold_install_bootstrap",
                  "test_installer_render_contents"):
        globals()[name]()
        print(f"  ok {name}")
    print("WHISP2_144 PASS: clean install test (3 tests)")
    print("WHISP2_144R2_CLEAN_INSTALL_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
