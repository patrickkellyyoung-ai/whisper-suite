"""WHISP2-140-R2 acceptance: Linux/macOS curl installer & tarball release script.

Run: python tests/test_whisp_140_unix_installer.py
"""
from __future__ import annotations

import importlib.util
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "whisper_lang" / "ecosystem" / "unix_installer.py"
_spec = importlib.util.spec_from_file_location("unix_installer_under_test", MOD_PATH)
unix_installer = importlib.util.module_from_spec(_spec)
sys.modules["unix_installer_under_test"] = unix_installer
_spec.loader.exec_module(unix_installer)


def test_version_validation():
    assert unix_installer.validate_version("1.2.3") == "1.2.3"
    assert unix_installer.validate_version("1.2.3-rc.1") == "1.2.3-rc.1"
    for bad in (None, "", "1.2", "latest", 5):
        try:
            unix_installer.validate_version(bad)
        except unix_installer.InstallerError:
            pass
        else:
            raise AssertionError(f"expected InstallerError for version {bad!r}")


def test_build_release_tarball():
    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)
        pkg = tmp_root / "whisper_lang"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("__version__ = \"0.1.0\"\n", encoding="utf-8")
        (pkg / "core.py").write_text("def f() -> int:\n    return 1\n", encoding="utf-8")
        out_dir = tmp_root / "out"
        out_dir.mkdir()
        path = unix_installer.build_release_tarball(dest=out_dir, version="1.2.3", root=tmp_root)
        assert path.is_file() and path.name == "whisper_lang-1.2.3.tar.gz"
        with tarfile.open(path, "r:gz") as tar:
            names = tar.getnames()
        assert "whisper_lang/__init__.py" in names
        assert "whisper_lang/core.py" in names
        assert not any("__pycache__" in n for n in names)


def test_render_installer():
    text = unix_installer.render_installer(
        version="1.0.0", url="https://example/whisper_lang-1.0.0.tar.gz",
        sha256="a" * 64, prefix="$HOME/.local")
    assert "curl -fsSL" in text
    assert "tar -xzf" in text
    assert "mkdir -p" in text
    assert "1.0.0" in text
    assert "a" * 64 in text
    assert "$HOME/.local" in text
    text2 = unix_installer.render_installer(version="1.0.0", url="https://example/x.tar.gz")
    assert "curl -fsSL" in text2
    assert unix_installer.render_installer(version="1.0.0", url="u").count("sha256 mismatch") >= 1


def test_render_requires_url():
    try:
        unix_installer.render_installer(version="1.0.0", url=None)
    except unix_installer.InstallerError:
        pass
    else:
        raise AssertionError("expected InstallerError for missing url")


def test_write_installer():
    with tempfile.TemporaryDirectory() as td:
        path = unix_installer.write_installer(
            path=Path(td) / "install.sh", version="2.0.0",
            url="https://example/whisper_lang-2.0.0.tar.gz", sha256="b" * 64)
        assert path.is_file()
        text = path.read_text(encoding="utf-8")
        assert "curl -fsSL" in text
        assert "tar -xzf" in text


def main() -> int:
    for name in ("test_version_validation", "test_build_release_tarball",
                  "test_render_installer", "test_render_requires_url",
                  "test_write_installer"):
        globals()[name]()
        print(f"  ok {name}")
    print("WHISP2_140 PASS: unix installer (5 tests)")
    print("WHISP2_140R2_UNIX_INSTALLER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
