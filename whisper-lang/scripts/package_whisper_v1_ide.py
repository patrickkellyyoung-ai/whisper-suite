"""WHISP-711: separate optional Whisper IDE v1.0.0 release packager.

Builds the standalone optional-IDE release artifact: IDE assets +
launcher only, with the compiler deliberately NOT embedded (the IDE
requires an external standalone toolchain installation, enforced by
its launcher). Versus the WHISP-171 packager this adds the v1.0.0
release identity (product/version/channel in the manifest), fully
deterministic zip bytes (fixed timestamps/permissions), a
``.sha256`` sidecar checksum file, and a ``verify_ide_v1`` gate that
re-checks the manifest hashes (via the compiler packager's
``verify_package``) plus the separation invariants.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_whisper_compiler import MANIFEST, verify_package
from scripts.package_whisper_ide import LAUNCHER

PRODUCT = "whisper-ide"
VERSION = "1.0.0"
CHANNEL = "stable"
_ZIP_DATE = (2026, 1, 1, 0, 0, 0)
_EXTENSIONS = {".html", ".js", ".css", ".py", ".svg", ".png", ".ico", ".webp"}
_FORBIDDEN_PREFIXES = ("whisper_lang/", "whisper_lang\\")


class IdePackageError(RuntimeError):
    pass


def _collect_ide_files(source: Path) -> dict[str, bytes]:
    ide = source / "ide"
    for name in ("index.html", "server.py", "debug_bridge.py"):
        if not (ide / name).is_file():
            raise IdePackageError(f"required optional IDE asset missing: {ide / name}")
    contents: dict[str, bytes] = {}
    for path in sorted(ide.rglob("*")):
        if (not path.is_file() or path.suffix.lower() not in _EXTENSIONS
                or any(part in {"__pycache__", ".pytest_cache", "node_modules"}
                       for part in path.parts)):
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(ide.resolve()):
            raise IdePackageError(f"IDE assets must remain inside the IDE tree: {path}")
        contents[path.relative_to(source).as_posix()] = path.read_bytes()
    return contents


def _release_manifest(contents: dict[str, bytes]) -> dict:
    return {
        "format": 1,
        "product": PRODUCT,
        "version": VERSION,
        "channel": CHANNEL,
        "distribution": "optional-ide",
        "compiler_embedded": False,
        "external_toolchain_required": True,
        "apex_required": False,
        "files": {name: {"size": len(data),
                         "sha256": hashlib.sha256(data).hexdigest()}
                  for name, data in sorted(contents.items())},
    }


def _readme() -> bytes:
    return (
        "Whisper IDE v1.0.0 (optional, separate download)\n"
        "================================================\n"
        "This package contains ONLY the browser IDE shell and its backend.\n"
        "It does NOT contain the Whisper compiler/runtime. Install the standalone\n"
        "compiler package first (kept in a permanent directory), then run:\n\n"
        "    python -u run_whisper_ide.py --toolchain-root C:\\path\\to\\compiler --port 11436\n\n"
        "The IDE delegates to that installation's canonical CLI; it never ships\n"
        "a private compiler copy. APEX integration remains optional.\n"
    ).encode("utf-8")


def package_ide_v1(output: Path | str, *, source_root: Path | str = ROOT) -> dict:
    """Build the deterministic v1.0.0 optional-IDE zip (+ .sha256 sidecar)."""
    source = Path(source_root).resolve(strict=True)
    contents = _collect_ide_files(source)
    contents["run_whisper_ide.py"] = LAUNCHER.encode("utf-8")
    contents["README_IDE.txt"] = _readme()
    manifest = _release_manifest(contents)
    contents[MANIFEST] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")

    out = Path(output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=out.name + ".", suffix=".part",
                                     dir=out.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        with zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=9) as archive:
            for name, data in sorted(contents.items()):
                info = zipfile.ZipInfo(name, date_time=_ZIP_DATE)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                archive.writestr(info, data)
        verify_ide_v1(staging)
        os.replace(staging, out)
    finally:
        if staging.exists():
            staging.unlink()
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    sidecar = out.with_name(out.name + ".sha256")
    sidecar.write_text(f"{digest}  {out.name}\n", encoding="utf-8")
    return {
        "output": str(out),
        "sha256": digest,
        "sidecar": str(sidecar),
        "bytes": out.stat().st_size,
        "payload_files": len(manifest["files"]),
        "product": PRODUCT,
        "version": VERSION,
        "channel": CHANNEL,
        "compiler_embedded": False,
        "external_toolchain_required": True,
    }


def verify_ide_v1(path: Path | str) -> dict:
    """Verify a v1 IDE package: hashes (via verify_package) + separation."""
    target = Path(path)
    manifest = verify_package(target)
    if manifest.get("product") != PRODUCT or manifest.get("version") != VERSION:
        raise IdePackageError(
            f"not a {PRODUCT} v{VERSION} package: "
            f"product={manifest.get('product')!r} version={manifest.get('version')!r}")
    if manifest.get("compiler_embedded") is not False:
        raise IdePackageError("compiler_embedded must be False for the separate IDE package")
    if manifest.get("external_toolchain_required") is not True:
        raise IdePackageError("external_toolchain_required must be True")
    with zipfile.ZipFile(target) as archive:
        names = archive.namelist()
    embedded = [n for n in names
                if any(n.startswith(p) for p in _FORBIDDEN_PREFIXES)]
    if embedded:
        raise IdePackageError(f"compiler sources embedded in IDE package: {embedded[:3]}")
    if "run_whisper_ide.py" not in names or "ide/index.html" not in names:
        raise IdePackageError("package missing launcher or ide/index.html")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "dist" / f"whisper-ide-v{VERSION}.zip")
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--verify", type=Path, default=None,
                        help="verify an existing package instead of building")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.verify:
        manifest = verify_ide_v1(args.verify)
        print(f"verified {args.verify}: product={manifest['product']} "
              f"version={manifest['version']} files={len(manifest['files'])}")
        print("WHISP-711 PASS")
        return 0
    report = package_ide_v1(args.output, source_root=args.source_root)
    print(json.dumps(report, indent=2))
    print("WHISP-711 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
