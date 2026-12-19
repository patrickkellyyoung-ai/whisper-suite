"""WHISP-711 acceptance: v1.0.0 optional IDE package is separate, verified, deterministic."""
import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_whisper_v1_ide import (  # noqa: E402
    IdePackageError, package_ide_v1, verify_ide_v1,
)
from scripts.package_whisper_v1_ide import main as packager_main  # noqa: E402


def test_package_contents_and_separation(tmp_path):
    out = tmp_path / "whisper-ide-v1.0.0.zip"
    report = package_ide_v1(out)
    assert report["product"] == "whisper-ide" and report["version"] == "1.0.0"
    assert report["compiler_embedded"] is False
    assert report["external_toolchain_required"] is True
    assert report["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()

    with zipfile.ZipFile(out) as archive:
        names = archive.namelist()
    assert "run_whisper_ide.py" in names
    assert "ide/index.html" in names and "ide/server.py" in names
    assert "whisper-package.json" in names
    assert not any(n.startswith("whisper_lang/") for n in names)  # no compiler embedded

    sidecar = Path(report["sidecar"])
    assert sidecar.is_file()
    assert sidecar.read_text(encoding="utf-8").split()[0] == report["sha256"]


def test_manifest_identity_and_verify(tmp_path):
    out = tmp_path / "ide.zip"
    package_ide_v1(out)
    manifest = verify_ide_v1(out)
    assert manifest["version"] == "1.0.0" and manifest["channel"] == "stable"
    assert manifest["compiler_embedded"] is False
    assert manifest["external_toolchain_required"] is True
    assert manifest["files"], "manifest must list payload files with hashes"


def test_deterministic_bytes(tmp_path):
    first = tmp_path / "a.zip"
    second = tmp_path / "b.zip"
    package_ide_v1(first)
    package_ide_v1(second)
    assert first.read_bytes() == second.read_bytes()


def test_tampered_package_fails_verification(tmp_path):
    out = tmp_path / "ide.zip"
    package_ide_v1(out)
    with zipfile.ZipFile(out) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    contents["ide/index.html"] = b"<html>tampered</html>"
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        for name, data in sorted(contents.items()):
            archive.writestr(name, data)
    with pytest.raises(Exception):
        verify_ide_v1(bad)


def test_missing_assets_and_main(tmp_path, capsys):
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    with pytest.raises(IdePackageError, match="asset missing"):
        package_ide_v1(tmp_path / "x.zip", source_root=empty_root)
    out = tmp_path / "main.zip"
    assert packager_main(["--output", str(out)]) == 0
    text = capsys.readouterr().out
    assert "WHISP-711 PASS" in text and out.is_file()
    assert packager_main(["--verify", str(out)]) == 0
    assert "verified" in capsys.readouterr().out


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: v1.0.0 IDE package separate from compiler, verified, deterministic")
        print("WHISP-711 PASS: separate optional Whisper IDE `v1.0.0` release packager")
    raise SystemExit(rc)
