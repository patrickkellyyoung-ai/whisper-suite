"""WHISP-557 acceptance: export std.ui app as standalone desktop launcher bundle."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.packager import (  # noqa: E402
    BundleSpec, PackagerError, build_bundle, bundle_from_source,
    validate_bundle,
)

APP_SRC = (
    'title = "My App"\n'
    "width = 800\n"
    "height = 600\n"
    "body = [\n"
    '    ("h1", {"className": "wh-title"}, ["Hello Whisper"]),\n'
    '    ("p", None, ["Standalone desktop app."]),\n'
    "]\n"
)


def test_build_bundle_creates_all_files(tmp_path: Path) -> None:
    spec = BundleSpec(name="HelloApp", title="Hello Whisper", width=800, height=600)
    out = build_bundle(tmp_path / "bundle", spec, app_source=APP_SRC)
    assert out.is_dir()
    assert (out / "launch.pyw").is_file()
    assert (out / "manifest.json").is_file()
    assert (out / "app.wh").is_file()
    assert (out / "README.txt").is_file()


def test_manifest_is_valid_and_descriptive(tmp_path: Path) -> None:
    spec = BundleSpec(name="HelloApp", version="1.2.3", title="Hello Whisper")
    out = build_bundle(tmp_path / "bundle", spec, app_source=APP_SRC)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["kind"] == "whisper-ui-desktop-bundle"
    assert manifest["name"] == "HelloApp"
    assert manifest["version"] == "1.2.3"
    assert manifest["title"] == "Hello Whisper"
    assert manifest["entry"] == "launch.pyw"
    assert manifest["app_source"] == "app.wh"


def test_launcher_embeds_app_and_window(tmp_path: Path) -> None:
    spec = BundleSpec(name="HelloApp", title="Hello Whisper", width=800, height=600)
    out = build_bundle(tmp_path / "bundle", spec, app_source=APP_SRC)
    launcher = (out / "launch.pyw").read_text(encoding="utf-8")
    assert "WHISP-557" in launcher
    assert "Window(" in launcher
    assert "app.wh" in launcher
    assert "webbrowser.open" in launcher


def test_validate_bundle_ok(tmp_path: Path) -> None:
    spec = BundleSpec(name="HelloApp")
    out = build_bundle(tmp_path / "bundle", spec, app_source=APP_SRC)
    report = validate_bundle(out)
    assert report["ok"] is True, report["problems"]
    assert report["name"] == "HelloApp"
    assert "launch.pyw" in report["files"]
    assert "manifest.json" in report["files"]
    assert "app.wh" in report["files"]


def test_validate_bundle_rejects_missing_manifest(tmp_path: Path) -> None:
    folder = tmp_path / "empty"
    folder.mkdir()
    report = validate_bundle(folder)
    assert report["ok"] is False
    assert any("manifest.json" in p for p in report["problems"])


def test_validate_bundle_rejects_missing_entry(tmp_path: Path) -> None:
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "manifest.json").write_text(
        json.dumps({"kind": "whisper-ui-desktop-bundle", "entry": "nope.pyw",
                    "app_source": "app.wh"}),
        encoding="utf-8")
    report = validate_bundle(folder)
    assert report["ok"] is False
    assert any("entry launcher missing" in p for p in report["problems"])


def test_bundle_from_source_packages_raw_wh(tmp_path: Path) -> None:
    out = bundle_from_source(APP_SRC, tmp_path / "b", "RawApp", title="Raw")
    assert out.is_dir()
    assert (out / "app.wh").read_text(encoding="utf-8") == APP_SRC
    report = validate_bundle(out)
    assert report["ok"] is True


def test_invalid_spec_raises() -> None:
    with pytest.raises(PackagerError):
        BundleSpec(name="", version="0.1.0")
    with pytest.raises(PackagerError):
        BundleSpec(name="X", width=0)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    for t in tests:
        try:
            t(tmp)
        except TypeError:
            t()
        print(f"  ok {t.__name__}")
    print("WHISP-557 PASS: std.ui desktop launcher bundle export verified")
    print("WHISP557_PACKAGER_OK")
