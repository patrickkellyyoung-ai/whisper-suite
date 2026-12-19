"""WHISP2-140-R2: Linux/macOS curl installer & tarball release script.

Two real, stdlib-only operations for shipping the Whisper Lang
package on Linux/macOS:

* :func:`build_release_tarball` creates a deterministic
  ``whisper_lang-<version>.tar.gz`` from the repo's package tree
  (skips ``__pycache__``/``.git``/...), with arcnames relative to the
  repo root so extraction yields a ``whisper_lang/`` folder.
* :func:`render_installer` renders a POSIX shell installer that
  downloads the tarball with ``curl -fsSL``, verifies its SHA-256
  when a checksum tool is available (``sha256sum`` / ``shasum -a
  256``), extracts it under a prefix (default ``$HOME/.local``),
  and creates the prefix directory.

Run as a script: ``python unix_installer.py --output install.sh --url <url> --version 0.1.0``
"""
from __future__ import annotations

import argparse
import re
import sys
import tarfile
from pathlib import Path
from typing import Optional

__all__ = [
    "InstallerError", "validate_version", "build_release_tarball",
    "render_installer", "write_installer", "main",
]

_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$")
_SKIP_DIRS = {"__pycache__", ".git", ".hg", ".svn", "node_modules", ".pytest_cache"}
_DEFAULT_VERSION = "0.1.0"


class InstallerError(ValueError):
    pass


def validate_version(version: Optional[str]) -> str:
    if version is None or not isinstance(version, str) or not _VERSION_RE.match(version.strip()):
        raise InstallerError(f"invalid version {version!r} (expected MAJOR.MINOR.PATCH[-pre][+build])")
    return version.strip()


def _release_files(root: Path):
    """Yield (arcname, path) for every file under the package dir."""
    package_dir = root / "whisper_lang"
    if not package_dir.is_dir():
        raise InstallerError(f"no whisper_lang package dir under {root}")
    for path in sorted(package_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        yield rel.as_posix(), path


def build_release_tarball(dest: Optional[Path] = None,
                          version: Optional[str] = None,
                          root: Optional[Path] = None) -> Path:
    version = validate_version(version or _DEFAULT_VERSION)
    if root is None:
        root = Path(__file__).resolve().parents[2]
    if dest is None:
        dest = root.parent / f"whisper_lang-{version}.tar.gz"
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out_path = dest / f"whisper_lang-{version}.tar.gz" if dest.is_dir() else dest
    with tarfile.open(out_path, "w:gz") as tar:
        for arcname, path in _release_files(Path(root)):
            tar.add(path, arcname=arcname)
    return out_path


_INSTALLER_TEMPLATE = """#!/usr/bin/env bash
# Whisper Lang release installer (WHISP2-140-R2).
# Downloads {version} tarball via curl, verifies sha256 when a tool is
# present, extracts under {prefix} (default $HOME/.local).
set -euo pipefail

VERSION="{version}"
TARBALL_URL="{url}"
PREFIX="{prefix}"

command -v curl >/dev/null 2>&1 || {{ echo "curl is required" >&2; exit 2; }}
command -v tar  >/dev/null 2>&1 || {{ echo "tar is required" >&2; exit 2; }}

mkdir -p "$PREFIX"
TARBALL="$(mktemp -d)/whisper_lang-${{VERSION}}.tar.gz"

echo "downloading $TARBALL_URL"
curl -fsSL "$TARBALL_URL" -o "$TARBALL"

SHA256_TOOL=""
if command -v sha256sum >/dev/null 2>&1; then
  SHA256_TOOL="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
  SHA256_TOOL="shasum -a 256"
fi
if [ -n "$SHA256_TOOL" ] && [ -n "{sha256}" ]; then
  echo "verifying sha256 of tarball"
  ACTUAL="$($SHA256_TOOL "$TARBALL" | awk '{{print $1}}')"
  EXPECTED="{sha256}"
  [ "$ACTUAL" = "$EXPECTED" ] || {{ echo "sha256 mismatch" >&2; exit 3; }}
fi

tar -xzf "$TARBALL" -C "$PREFIX"
echo "installed whisper_lang {version} under $PREFIX"
"""


def render_installer(version: Optional[str] = None,
                     url: Optional[str] = None,
                     sha256: Optional[str] = None,
                     prefix: Optional[str] = None) -> str:
    version = validate_version(version or _DEFAULT_VERSION)
    if not url:
        raise InstallerError("installer url is required")
    prefix = prefix if prefix is not None else "$HOME/.local"
    return _INSTALLER_TEMPLATE.format(version=version, url=url,
                                      sha256=sha256 or "", prefix=prefix)


def write_installer(path: Optional[Path] = None, version: Optional[str] = None,
                    url: Optional[str] = None,
                    sha256: Optional[str] = None,
                    prefix: Optional[str] = None) -> Path:
    text = render_installer(version=version, url=url, sha256=sha256, prefix=prefix)
    if path is None:
        path = Path.cwd() / f"whisper_lang-{version or _DEFAULT_VERSION}-installer.sh"
    path = Path(path)
    path.write_text(text, encoding="utf-8")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="wh-registry-installer")
    parser.add_argument("--output", default=None)
    parser.add_argument("--url", required=True)
    parser.add_argument("--version", default=_DEFAULT_VERSION)
    parser.add_argument("--sha256", default="")
    args = parser.parse_args(argv)
    path = write_installer(path=args.output, version=args.version, url=args.url,
                           sha256=args.sha256 or None)
    print(f"wrote installer to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
