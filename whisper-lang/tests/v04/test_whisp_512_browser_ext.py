"""WHISP-512 acceptance: Browser extension generator (MV3 folder)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.browser_ext import (  # noqa: E402
    ExtensionError, ExtensionMetadata, build_extension, render_manifest,
    validate_extension_folder,
)


def _write_wh(tmp_path: Path, name: str = "highlighter.wh") -> Path:
    wh = tmp_path / name
    wh.write_text(
        'fn init() {\n  let msg = "Whisper active"\n  print(msg)\n}\ninit()\n',
        encoding="utf-8",
    )
    return wh


def test_build_extension_generates_mv3_folder(tmp_path: Path) -> None:
    wh = _write_wh(tmp_path)
    out = build_extension(
        wh,
        meta=ExtensionMetadata(
            name="Whisper Highlighter",
            version="1.0.0",
            matches=["https://example.com/*"],
        ),
    )
    assert out.is_dir()
    assert (out / "manifest.json").is_file()
    assert (out / "background.js").is_file()
    assert (out / "content.js").is_file()
    assert (out / "popup.html").is_file()

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert manifest["name"] == "Whisper Highlighter"
    assert manifest["version"] == "1.0.0"
    assert manifest["background"]["service_worker"] == "background.js"
    assert manifest["content_scripts"][0]["matches"] == ["https://example.com/*"]
    assert manifest["content_scripts"][0]["js"] == ["content.js"]
    assert manifest["action"]["default_popup"] == "popup.html"


def test_content_script_lowers_wh_to_js(tmp_path: Path) -> None:
    wh = _write_wh(tmp_path)
    out = build_extension(wh, meta=ExtensionMetadata(name="X", version="0.1.0"))
    content = (out / "content.js").read_text(encoding="utf-8")
    assert "'use strict';" in content
    assert "function init()" in content
    assert "console.log(msg)" in content


def test_validate_extension_folder_ok(tmp_path: Path) -> None:
    wh = _write_wh(tmp_path)
    out = build_extension(wh, meta=ExtensionMetadata(name="X", version="0.1.0"))
    report = validate_extension_folder(out)
    assert report["ok"] is True, report["problems"]
    assert report["manifest_version"] == 3
    assert report["name"] == "X"
    assert "manifest.json" in report["files"]
    assert "content.js" in report["files"]
    assert "background.js" in report["files"]
    assert "popup.html" in report["files"]


def test_validate_extension_folder_rejects_bad_manifest(tmp_path: Path) -> None:
    folder = tmp_path / "bad_ext"
    folder.mkdir()
    (folder / "manifest.json").write_text(
        json.dumps({"manifest_version": 2, "name": "Old"}), encoding="utf-8")
    report = validate_extension_folder(folder)
    assert report["ok"] is False
    assert any("manifest_version must be 3" in p for p in report["problems"])
    assert any("background.service_worker" in p for p in report["problems"])


def test_validate_extension_folder_rejects_missing_manifest(tmp_path: Path) -> None:
    folder = tmp_path / "empty"
    folder.mkdir()
    try:
        validate_extension_folder(folder)
        raise AssertionError("expected ExtensionError")
    except ExtensionError:
        pass


def test_render_manifest_validates_metadata(tmp_path: Path = None) -> None:
    try:
        render_manifest(ExtensionMetadata(name="", version="0.1.0"))
        raise AssertionError("expected ExtensionError for empty name")
    except ExtensionError:
        pass
    try:
        render_manifest(ExtensionMetadata(name="X", version="not-semver"))
        raise AssertionError("expected ExtensionError for bad version")
    except ExtensionError:
        pass


def test_build_extension_missing_source(tmp_path: Path) -> None:
    try:
        build_extension(tmp_path / "nope.wh")
        raise AssertionError("expected ExtensionError")
    except ExtensionError:
        pass


def test_default_output_folder_is_sibling(tmp_path: Path) -> None:
    wh = _write_wh(tmp_path, name="app.wh")
    out = build_extension(wh, meta=ExtensionMetadata(name="App", version="0.1.0"))
    assert out == tmp_path / "app_ext"
    assert out.is_dir()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t(Path(__import__("tempfile").mkdtemp()))
        print(f"  ok {t.__name__}")
    print("WHISP-512 PASS: browser extension generator (MV3) verified")
    print("WHISP512_BROWSER_EXT_OK")
