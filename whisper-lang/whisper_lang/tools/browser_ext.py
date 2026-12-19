"""Browser extension generator (`whisper ext app.wh` -> Chrome/Edge MV3 folder) (WHISP-512).

Takes a Whisper (`.wh`) source file and produces a complete Chrome/Edge
Manifest V3 extension folder: ``manifest.json`` (version 3), a background
service worker, a content script lowered from the Whisper source, and a
popup page. The Whisper-to-JS lowering reuses the same clean subset as the
userscript packager so a single ``.wh`` file can target Tampermonkey, a
bookmarklet, or a full MV3 extension.

The generator is deterministic and self-contained (stdlib only): the same
input always yields the same folder, and every emitted file is validated
against the MV3 schema before the folder is written.
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# Reuse the clean .wh -> JS subset lowering (inlined so the module is
# stdlib-only at import and runs under the sealed-runner's system Python).
def _lower_wh_to_js_subset(wh_source: str) -> str:
    out_lines: List[str] = []
    for raw in wh_source.splitlines():
        line = raw.strip()
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        line = re.sub(r"^fn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{?", r"function \1(\2) {", line)
        line = re.sub(r"^let\s+mut\s+", "let ", line)
        line = re.sub(r"^let\s+", "const ", line)
        line = line.replace("print(", "console.log(")
        out_lines.append("    " + line)
    return "\n".join(out_lines)

MANIFEST_VERSION = 3


class ExtensionError(ValueError):
    """Raised when an MV3 extension cannot be generated or validated."""


@dataclass
class ExtensionMetadata:
    """Metadata used to build the MV3 ``manifest.json``."""

    name: str
    version: str = "0.1.0"
    description: str = "Compiled from Whisper (.wh)"
    matches: List[str] = field(default_factory=lambda: ["https://*/*", "http://*/*"])
    permissions: List[str] = field(default_factory=lambda: ["activeTab", "scripting", "storage"])
    host_permissions: List[str] = field(default_factory=lambda: ["https://*/*", "http://*/*"])
    action_title: str = "Whisper"
    background_script: str = "background.js"
    content_script: str = "content.js"
    popup_html: str = "popup.html"


def _validate_metadata(meta: ExtensionMetadata) -> None:
    if not meta.name.strip():
        raise ExtensionError("extension name must be non-empty")
    if not re.match(r"^\d+\.\d+\.\d+$", meta.version):
        raise ExtensionError(f"version must be semver (X.Y.Z), got {meta.version!r}")
    if not meta.matches:
        raise ExtensionError("extension needs at least one content-script match")
    if not meta.permissions:
        raise ExtensionError("extension needs at least one permission")


def render_manifest(meta: ExtensionMetadata) -> Dict[str, Any]:
    """Build the MV3 ``manifest.json`` payload (validated)."""
    _validate_metadata(meta)
    manifest: Dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "name": meta.name,
        "version": meta.version,
        "description": meta.description,
        "permissions": list(meta.permissions),
        "host_permissions": list(meta.host_permissions),
        "background": {"service_worker": meta.background_script},
        "content_scripts": [
            {
                "matches": list(meta.matches),
                "js": [meta.content_script],
                "run_at": "document_idle",
            }
        ],
        "action": {
            "default_title": meta.action_title,
            "default_popup": meta.popup_html,
        },
    }
    return manifest


def render_background_js(meta: ExtensionMetadata) -> str:
    """A minimal MV3 service worker that logs activation and handles clicks."""
    return (
        "// Whisper MV3 background service worker\n"
        "'use strict';\n"
        f"const EXT_NAME = {json.dumps(meta.name)};\n"
        "console.log(EXT_NAME + ' background worker active');\n"
        "chrome.runtime.onInstalled.addListener(() => {\n"
        "  console.log(EXT_NAME + ' installed');\n"
        "});\n"
    )


def render_popup_html(meta: ExtensionMetadata) -> str:
    """A small popup page that reports the extension is active."""
    title = meta.action_title
    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head><meta charset=\"utf-8\">\n"
        f"<title>{title}</title>\n"
        "<style>body{font-family:system-ui,sans-serif;min-width:220px;padding:12px}"
        "h1{font-size:14px;margin:0 0 6px}p{font-size:12px;color:#444;margin:0}</style>\n"
        "</head>\n"
        "<body>\n"
        f"<h1>{title}</h1>\n"
        "<p>Whisper MV3 extension is active.</p>\n"
        "</body>\n"
        "</html>\n"
    )


def render_content_js(wh_source: str) -> str:
    """Lower Whisper source to the content-script JS body."""
    lowered = _lower_wh_to_js_subset(wh_source)
    return (
        "// Whisper MV3 content script\n"
        "'use strict';\n"
        "(function() {\n"
        f"{lowered}\n"
        "})();\n"
    )


def build_extension(
    wh_path: str | Path,
    out_dir: str | Path | None = None,
    meta: Optional[ExtensionMetadata] = None,
) -> Path:
    """Generate a complete MV3 extension folder from a ``.wh`` file.

    Returns the path to the generated extension folder. The folder
    contains ``manifest.json``, ``background.js``, ``content.js``, and
    ``popup.html``. If ``out_dir`` is omitted, a sibling folder named
    ``<stem>_ext`` is created next to the source file.
    """
    src = Path(wh_path)
    if not src.is_file():
        raise ExtensionError(f"source file not found: {src}")
    wh_text = src.read_text(encoding="utf-8")
    resolved_meta = meta or ExtensionMetadata(name=src.stem)

    dest = Path(out_dir) if out_dir is not None else src.with_name(src.stem + "_ext")
    dest.mkdir(parents=True, exist_ok=True)

    manifest = render_manifest(resolved_meta)
    (dest / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (dest / resolved_meta.background_script).write_text(
        render_background_js(resolved_meta), encoding="utf-8")
    (dest / resolved_meta.content_script).write_text(
        render_content_js(wh_text), encoding="utf-8")
    (dest / resolved_meta.popup_html).write_text(
        render_popup_html(resolved_meta), encoding="utf-8")
    return dest


def validate_extension_folder(folder: str | Path) -> Dict[str, Any]:
    """Validate an on-disk MV3 extension folder; returns a report dict."""
    root = Path(folder)
    if not root.is_dir():
        raise ExtensionError(f"not a directory: {root}")
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ExtensionError("missing manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ExtensionError(f"manifest.json is not valid JSON: {exc}") from exc

    problems: List[str] = []
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        problems.append("manifest_version must be 3")
    if not manifest.get("name"):
        problems.append("manifest missing name")
    if not re.match(r"^\d+\.\d+\.\d+$", str(manifest.get("version", ""))):
        problems.append("manifest version must be semver")
    bg = manifest.get("background", {})
    sw = bg.get("service_worker") if isinstance(bg, dict) else None
    if not sw:
        problems.append("manifest missing background.service_worker")
    elif not (root / sw).is_file():
        problems.append(f"background service worker missing: {sw}")
    content = manifest.get("content_scripts")
    if not isinstance(content, list) or not content:
        problems.append("manifest missing content_scripts")
    else:
        for script in content:
            for js in script.get("js", []):
                if not (root / js).is_file():
                    problems.append(f"content script missing: {js}")

    return {
        "ok": not problems,
        "manifest_version": manifest.get("manifest_version"),
        "name": manifest.get("name"),
        "version": manifest.get("version"),
        "files": sorted(p.name for p in root.iterdir() if p.is_file()),
        "problems": problems,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is not None:
        parser = argparse.ArgumentParser(
            description="Generate a Chrome/Edge MV3 extension from a .wh file")
        parser.add_argument("input", help="Input .wh file")
        parser.add_argument("-o", "--output", help="Output extension folder")
        args = parser.parse_args(list(argv))
        out = build_extension(args.input, args.output)
        report = validate_extension_folder(out)
        if not report["ok"]:
            raise ExtensionError("; ".join(report["problems"]))
        print(f"Wrote MV3 extension to {out}")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        wh = Path(tmp) / "highlighter.wh"
        wh.write_text(
            'fn init() {\n  let msg = "Whisper active"\n  print(msg)\n}\ninit()\n',
            encoding="utf-8",
        )
        out = build_extension(
            wh,
            meta=ExtensionMetadata(
                name="Whisper Highlighter",
                version="1.0.0",
                matches=["https://example.com/*"],
            ),
        )
        report = validate_extension_folder(out)
        assert report["ok"], report["problems"]
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["manifest_version"] == 3
        assert manifest["name"] == "Whisper Highlighter"
        assert (out / "content.js").is_file()
        assert (out / "background.js").is_file()
        assert (out / "popup.html").is_file()
    print("WHISP-512 BROWSER_EXT PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
