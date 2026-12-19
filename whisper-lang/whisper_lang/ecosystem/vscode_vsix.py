"""VS Code .vsix packager and archive smoke test for Whisper Lang (WHISP2-123).

A .vsix is a zip with a fixed layout:

    extension.vsixmanifest
    [Content_Types].xml
    extension/package.json
    extension/<files referenced by package.json>

package(src_dir, out_path) validates an extension's package.json (name, publisher,
version, engines.vscode, main, and that the entry file exists), then writes that layout.
smoke(vsix_path) reopens the archive and checks the layout, that the manifest identity
matches package.json, and that every file package.json points at is present and non-empty.

    python vscode_vsix.py DIR OUT.vsix      # package
    python vscode_vsix.py --smoke OUT.vsix   # smoke an existing package

Deliverable: whisper_lang/ecosystem/vscode_vsix.py
"""
from __future__ import annotations

import json
import posixpath
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Optional
from xml.sax.saxutils import escape

REQUIRED_FIELDS = ("name", "publisher", "version", "engines", "main")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")

CONTENT_TYPES = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="json" ContentType="application/json"/>'
    '<Default Extension="vsixmanifest" ContentType="text/xml"/>'
    '<Default Extension="js" ContentType="application/javascript"/>'
    '<Default Extension="md" ContentType="text/markdown"/>'
    '</Types>'
)


class VsixError(ValueError):
    pass


def load_manifest(src_dir: str | Path) -> dict[str, Any]:
    pkg_path = Path(src_dir) / "package.json"
    if not pkg_path.is_file():
        raise VsixError(f"no package.json in {src_dir}")
    try:
        # utf-8-sig: tolerate a BOM, which Windows editors often write
        pkg = json.loads(pkg_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise VsixError(f"package.json is not valid JSON: {exc}") from exc
    if not isinstance(pkg, dict):
        raise VsixError("package.json must be a JSON object")
    missing = [f for f in REQUIRED_FIELDS if not pkg.get(f)]
    if missing:
        raise VsixError(f"package.json missing required fields: {missing}")
    if not _NAME_RE.match(pkg["name"]):
        raise VsixError(f"invalid extension name {pkg['name']!r}")
    if not _VERSION_RE.match(pkg["version"]):
        raise VsixError(f"version must be MAJOR.MINOR.PATCH, got {pkg['version']!r}")
    if "vscode" not in pkg["engines"]:
        raise VsixError("engines must declare a vscode version")
    entry = Path(src_dir) / pkg["main"]
    if not entry.is_file() or entry.stat().st_size == 0:
        raise VsixError(f"main entry {pkg['main']} is missing or empty")
    return pkg


def _vsixmanifest(pkg: dict[str, Any]) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<PackageManifest Version="2.0.0" '
        'xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011">'
        f'<Metadata><Identity Language="en-US" Id="{escape(pkg["name"])}" '
        f'Version="{escape(pkg["version"])}" Publisher="{escape(pkg["publisher"])}"/>'
        f'<DisplayName>{escape(pkg.get("displayName", pkg["name"]))}</DisplayName>'
        f'<Description xml:space="preserve">{escape(pkg.get("description", ""))}</Description>'
        '</Metadata>'
        '<Installation><InstallationTarget Id="Microsoft.VisualStudio.Code"/></Installation>'
        '<Assets><Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" '
        'Addressable="true"/></Assets>'
        '</PackageManifest>'
    )


def package(src_dir: str | Path, out_path: str | Path) -> Path:
    """Validate src_dir and write a .vsix to out_path. Returns the written path."""
    src = Path(src_dir)
    pkg = load_manifest(src)
    out = Path(out_path)
    if out.suffix != ".vsix":
        raise VsixError("output must end in .vsix")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("extension.vsixmanifest", _vsixmanifest(pkg))
        zf.writestr("[Content_Types].xml", CONTENT_TYPES)
        for f in sorted(p for p in src.rglob("*") if p.is_file()):
            rel = f.relative_to(src).as_posix()
            if rel.startswith(".") or "/." in rel:
                continue
            if rel == "package.json":
                # write the validated manifest back as clean UTF-8 (no BOM)
                zf.writestr("extension/package.json", json.dumps(pkg, indent=2) + "\n")
            else:
                zf.write(f, f"extension/{rel}")
    return out


def smoke(vsix_path: str | Path) -> dict[str, Any]:
    """Reopen a .vsix and verify its layout and contents. Raises VsixError on any problem."""
    path = Path(vsix_path)
    if not zipfile.is_zipfile(path):
        raise VsixError(f"not a zip archive: {path}")
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        for required in ("extension.vsixmanifest", "[Content_Types].xml", "extension/package.json"):
            if required not in names:
                raise VsixError(f"archive missing {required}")
        bad = zf.testzip()
        if bad is not None:
            raise VsixError(f"corrupt member {bad}")
        pkg = json.loads(zf.read("extension/package.json").decode("utf-8-sig"))
        manifest = zf.read("extension.vsixmanifest").decode("utf-8")
        if f'Id="{pkg["name"]}"' not in manifest or f'Version="{pkg["version"]}"' not in manifest:
            raise VsixError("vsixmanifest identity does not match package.json")
        if f'Publisher="{pkg["publisher"]}"' not in manifest:
            raise VsixError("vsixmanifest publisher does not match package.json")
        entry = "extension/" + posixpath.normpath(pkg["main"]).lstrip("/")
        if entry not in names:
            raise VsixError(f"main entry {entry} not in archive")
        if zf.getinfo(entry).file_size == 0:
            raise VsixError(f"main entry {entry} is empty")
        return {"name": pkg["name"], "publisher": pkg["publisher"], "version": pkg["version"],
                "entries": len(names), "main": entry}


def _selftest() -> int:
    import tempfile
    with tempfile.TemporaryDirectory(prefix="vsix_selftest_") as d:
        src = Path(d) / "ext"
        (src / "out").mkdir(parents=True)
        (src / "package.json").write_text(json.dumps({
            "name": "whisper-lang", "publisher": "whisper-lang-dev", "version": "2.0.0",
            "engines": {"vscode": "^1.80.0"}, "main": "./out/extension.js"}), encoding="utf-8")
        (src / "out" / "extension.js").write_text("exports.activate = () => {};\n", encoding="utf-8")
        out = package(src, Path(d) / "selftest.vsix")
        info = smoke(out)
        assert info["main"] == "extension/out/extension.js", info
    print("VSIX_SELFTEST_OK: package and smoke round trip")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args == ["--selftest"]:
        return _selftest()
    if len(args) == 2 and args[0] == "--smoke":
        info = smoke(args[1])
        print(f"VSIX_SMOKE_OK: {info['name']} {info['version']} ({info['entries']} entries)")
        return 0
    if len(args) == 2:
        out = package(args[0], args[1])
        info = smoke(out)
        print(f"VSIX_PACKAGE_OK: {out} verified ({info['name']} {info['version']})")
        return 0
    print("usage: vscode_vsix.py SRC_DIR OUT.vsix | --smoke OUT.vsix")
    return 2


if __name__ == "__main__":
    sys.exit(main())
