"""Verify the shipped source bundle and reproducible file-level checksums."""
import hashlib
import json
from zipfile import ZipFile

import pytest

from release_v2 import ROOT, build_release


def test_real_studio_bundle_is_reproducible(tmp_path):
    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    manifest = build_release(ROOT, a)
    build_release(ROOT, b)
    assert a.read_bytes() == b.read_bytes()
    with ZipFile(a) as bundle:
        assert json.loads(bundle.read("manifest.json")) == manifest
        assert {"apex/__main__.py", "ui/index.html", "LICENSE"} <= set(bundle.namelist())
        assert len(bundle.namelist()) == len(manifest["files"]) + 1
        for item in manifest["files"]:
            payload = bundle.read(item["path"])
            assert payload == (ROOT / item["path"]).read_bytes()
            assert len(payload) == item["bytes"]
            assert hashlib.sha256(payload).hexdigest() == item["sha256"]
        assert not any(name.endswith((".db", ".pyc")) or "/test_" in name for name in bundle.namelist())


def test_missing_ui_does_not_replace_existing_archive(tmp_path):
    target = tmp_path / "release.zip"
    target.write_bytes(b"previous release")
    with pytest.raises(ValueError, match="release input"):
        build_release(tmp_path, target)
    assert target.read_bytes() == b"previous release"
