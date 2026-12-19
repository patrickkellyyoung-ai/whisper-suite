"""Tests for local & HTTP package registry client (WHISP-663)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.pkg.registry_client import LocalRegistryClient


def test_publish_search_and_install_roundtrip(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "vec_utils"
    (pkg_dir / "src").mkdir(parents=True)
    (pkg_dir / "src" / "lib.wh").write_text("fn dot() -> i64 { return 1 }\n", encoding="utf-8")

    reg = LocalRegistryClient(tmp_path / "reg")
    manifest = reg.publish(pkg_dir, name="vec_utils", version="0.2.0", description="Vector utilities")
    assert manifest.name == "vec_utils"
    assert len(manifest.sha256) == 64

    found = reg.search("vector")
    assert len(found) == 1
    assert found[0].version == "0.2.0"

    dest = tmp_path / "deps"
    installed_path = reg.install("vec_utils", dest, version="0.2.0")
    assert (installed_path / "src" / "lib.wh").read_text(encoding="utf-8").startswith("fn dot()")


def test_install_missing_package_raises(tmp_path: Path) -> None:
    reg = LocalRegistryClient(tmp_path / "reg")
    with pytest.raises(KeyError):
        reg.install("nonexistent_pkg", tmp_path / "deps")
