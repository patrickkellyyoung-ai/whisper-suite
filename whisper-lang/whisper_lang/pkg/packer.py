"""WHISP-669: package tarball/zip builder & manifest validator (``whisper pkg pack``).

Turns a package directory into a single distributable ``.zip``:

* the ``whisper.toml`` manifest is validated first (name, strict
  semver, ``.wh`` entry, dependency specs) and the entry file must
  exist inside the package root;
* build junk and VCS data are excluded (``.git``, ``__pycache__``,
  ``*.pyc``, ``dist``, editor swaps) while everything else is packed;
* the archive is **deterministic**: entries are sorted, timestamps are
  pinned to 1980-01-01, permissions are normalised and the compression
  level is fixed, so packing the same tree twice yields byte-identical
  archives and the same SHA-256;
* a ``pack_manifest.json`` inside the archive records every file with
  its size and SHA-256, which :func:`inspect_package` uses to prove
  nothing was added, removed or modified after packing.

Archive members are always written with POSIX relative names; when
inspecting, absolute paths and ``..`` traversal are rejected instead of
being trusted.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence

from whisper_lang.pkg.manifest import Manifest, ManifestError, load_manifest

__all__ = [
    "PackError",
    "PackResult",
    "PackInspection",
    "PACK_MANIFEST_NAME",
    "DEFAULT_EXCLUDES",
    "collect_files",
    "build_package",
    "inspect_package",
    "verify_package",
    "main",
]

PACK_MANIFEST_NAME = "pack_manifest.json"
PACK_FORMAT = 1

#: Directory names, file names and glob patterns that never belong in a package.
DEFAULT_EXCLUDES: tuple[str, ...] = (
    ".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
    "*.pyc", "*.pyo", ".DS_Store", "Thumbs.db", "*.swp", "*~",
    ".venv", "venv", "node_modules", "dist", "build", "*.egg-info",
    PACK_MANIFEST_NAME, "*.whisper-pack.zip",
)

_FIXED_DATE = (1980, 1, 1, 0, 0, 0)
_FILE_MODE = 0o644


class PackError(ValueError):
    """Packing failed: bad manifest, missing entry, unsafe path, ..."""


@dataclass
class PackResult:
    path: Path
    sha256: str
    size: int
    files: tuple[str, ...]
    manifest: Manifest
    manifest_hash: str = ""

    def to_dict(self) -> dict:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "size": self.size,
            "files": list(self.files),
            "package": {"name": self.manifest.name, "version": self.manifest.version,
                        "entry": self.manifest.entry, "kind": self.manifest.kind},
            "manifest_sha256": self.manifest_hash,
        }


@dataclass
class PackInspection:
    path: Path
    package: dict
    files: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.modified or self.problems)

    def to_dict(self) -> dict:
        return {
            "path": str(self.path),
            "ok": self.ok,
            "package": self.package,
            "files": list(self.files),
            "missing": list(self.missing),
            "extra": list(self.extra),
            "modified": list(self.modified),
            "problems": list(self.problems),
        }

    def format_text(self) -> str:
        name = self.package.get("name", "?")
        version = self.package.get("version", "?")
        lines = [f"package {name} {version}: {'OK' if self.ok else 'FAILED'}"]
        lines.append(f"files: {len(self.files)}")
        for label, items in (("missing", self.missing), ("extra", self.extra),
                             ("modified", self.modified), ("problems", self.problems)):
            for item in items:
                lines.append(f"  {label}: {item}")
        return "\n".join(lines)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches(rel: str, patterns: Sequence[str]) -> bool:
    parts = rel.split("/")
    for pattern in patterns:
        if fnmatch.fnmatch(rel, pattern):
            return True
        if any(fnmatch.fnmatch(part, pattern) for part in parts):
            return True
    return False


def collect_files(root: str | Path, exclude: Iterable[str] = DEFAULT_EXCLUDES,
                  include: Iterable[str] | None = None) -> list[tuple[str, Path]]:
    """Return ``(posix_relative_path, absolute_path)`` pairs, sorted by path."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise PackError(f"package root {root} is not a directory")
    patterns = tuple(exclude)
    includes = tuple(include) if include is not None else None
    found: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        dirnames[:] = sorted(
            name for name in dirnames
            if not _matches(name if rel_dir == "." else f"{rel_dir}/{name}", patterns)
        )
        for name in sorted(filenames):
            absolute = Path(dirpath) / name
            rel = name if rel_dir == "." else f"{rel_dir}/{name}"
            if _matches(rel, patterns):
                continue
            if includes is not None and not any(fnmatch.fnmatch(rel, pat) for pat in includes):
                continue
            if absolute.is_symlink():
                # Follow only links that stay inside the package root; a link
                # pointing out of tree would leak foreign files into the archive.
                target = absolute.resolve()
                try:
                    target.relative_to(root)
                except ValueError:
                    raise PackError(f"file {rel} is a symlink pointing outside the package root")
            found.append((rel, absolute))
    found.sort(key=lambda item: item[0])
    return found


def _safe_relpath(rel: str) -> str:
    pure = PurePosixPath(rel)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise PackError(f"unsafe archive path {rel!r}")
    return pure.as_posix()


def _zipinfo(rel: str, *, compress_type: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(_safe_relpath(rel), date_time=_FIXED_DATE)
    info.compress_type = compress_type
    info.external_attr = _FILE_MODE << 16
    info.create_system = 3  # Unix, so permissions round-trip predictably
    return info


def build_package(root: str | Path, out: str | Path | None = None, *,
                  exclude: Iterable[str] = DEFAULT_EXCLUDES,
                  include: Iterable[str] | None = None,
                  compress: bool = True,
                  embed_manifest: bool = True) -> PackResult:
    """Validate ``root`` and write a deterministic package archive."""
    root = Path(root).expanduser().resolve()
    manifest_path = root / "whisper.toml"
    if not manifest_path.is_file():
        raise PackError(f"{root} is not a Whisper package: whisper.toml is missing")
    try:
        manifest = load_manifest(manifest_path)
    except (ManifestError, OSError) as exc:
        raise PackError(f"invalid package manifest: {exc}") from exc
    entry = root / manifest.entry
    try:
        entry.resolve().relative_to(root)
    except ValueError:
        raise PackError(f"manifest entry {manifest.entry!r} escapes the package root")
    if not entry.is_file():
        raise PackError(f"manifest entry {manifest.entry!r} does not exist in {root}")

    files = collect_files(root, exclude, include)
    if not any(rel == manifest.entry for rel, _ in files):
        raise PackError(f"entry {manifest.entry!r} is excluded by the pack filters")
    compress_type = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED

    records = []
    for rel, absolute in files:
        data = absolute.read_bytes()
        records.append({"path": rel, "size": len(data), "sha256": _sha256_bytes(data)})
    pack_manifest = {
        "pack_format": PACK_FORMAT,
        "package": {"name": manifest.name, "version": manifest.version,
                    "entry": manifest.entry, "kind": manifest.kind},
        "files": records,
    }
    manifest_bytes = json.dumps(pack_manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"

    if out is None:
        out_path = root / "dist" / f"{manifest.name}-{manifest.version}.zip"
    else:
        out_path = Path(out).expanduser()
        if out_path.is_dir():
            out_path = out_path / f"{manifest.name}-{manifest.version}.zip"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=compress_type,
                             compresslevel=9 if compress else None) as archive:
            if embed_manifest:
                archive.writestr(_zipinfo(PACK_MANIFEST_NAME, compress_type=compress_type),
                                 manifest_bytes)
            for rel, absolute in files:
                archive.writestr(_zipinfo(rel, compress_type=compress_type),
                                 absolute.read_bytes())
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return PackResult(
        path=out_path, sha256=_sha256_file(out_path), size=out_path.stat().st_size,
        files=tuple(rel for rel, _ in files), manifest=manifest,
        manifest_hash=_sha256_bytes(manifest_bytes),
    )


def inspect_package(path: str | Path) -> PackInspection:
    """Verify a packed archive against its embedded ``pack_manifest.json``."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise PackError(f"package archive {path} does not exist")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise PackError(f"{path} is not a readable zip archive: {exc}") from exc
    with archive:
        names = archive.namelist()
        problems: list[str] = []
        for name in names:
            try:
                _safe_relpath(name)
            except PackError as exc:
                problems.append(str(exc))
        if PACK_MANIFEST_NAME not in names:
            return PackInspection(path, {}, tuple(sorted(names)), (), (), (),
                                  tuple(problems + [f"{PACK_MANIFEST_NAME} is missing"]))
        try:
            payload = json.loads(archive.read(PACK_MANIFEST_NAME).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise PackError(f"{path}: corrupt {PACK_MANIFEST_NAME}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("pack_format") != PACK_FORMAT:
            raise PackError(f"{path}: unsupported pack format {payload!r}")
        package = payload.get("package") or {}
        declared = {}
        for record in payload.get("files", []):
            rel = _safe_relpath(str(record.get("path", "")))
            declared[rel] = (int(record.get("size", -1)), str(record.get("sha256", "")))
        actual = {name for name in names if name != PACK_MANIFEST_NAME}
        missing = tuple(sorted(set(declared) - actual))
        extra = tuple(sorted(actual - set(declared)))
        modified = []
        for rel in sorted(set(declared) & actual):
            expected_size, expected_hash = declared[rel]
            data = archive.read(rel)
            if len(data) != expected_size or _sha256_bytes(data) != expected_hash:
                modified.append(rel)
        if package.get("entry") and package["entry"] not in actual:
            problems.append(f"manifest entry {package['entry']!r} is absent from the archive")
        return PackInspection(path, dict(package), tuple(sorted(actual)), missing,
                              extra, tuple(modified), tuple(problems))


def verify_package(path: str | Path) -> bool:
    """``True`` when :func:`inspect_package` finds no problem."""
    return inspect_package(path).ok


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python -m whisper_lang.pkg.packer [root] [-o out.zip]``."""
    import argparse

    parser = argparse.ArgumentParser(prog="whisper pkg pack",
                                     description="build a deterministic package archive")
    parser.add_argument("root", nargs="?", default=".", help="package directory")
    parser.add_argument("-o", "--out", default=None, help="output .zip path")
    parser.add_argument("--no-compress", action="store_true", help="store instead of deflate")
    parser.add_argument("--exclude", action="append", default=[],
                        help="extra glob to exclude (repeatable)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    excludes = DEFAULT_EXCLUDES + tuple(args.exclude)
    try:
        result = build_package(args.root, args.out, exclude=excludes,
                               compress=not args.no_compress)
    except PackError as exc:
        print(f"whisper pkg pack: {exc}")
        return 2
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(f"packed {result.manifest.name} {result.manifest.version} -> {result.path}")
        print(f"  files: {len(result.files)}  size: {result.size}  sha256: {result.sha256}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
