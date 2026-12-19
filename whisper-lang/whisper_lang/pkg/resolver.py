"""WHISP-104: local & archive package resolver (`whisper pkg`).

Resolves Whisper package dependencies from local directories and zip
archives, verifies SHA-256 checksums before anything is installed, and
rejects ZipSlip entries (absolute paths, ``..`` traversal, drive-letter
and backslash escapes) so a hostile archive can never write outside its
install directory. Corrupt archives (bad zip, CRC or checksum mismatch)
raise typed ``ResolverError`` and leave no partial install behind.

Resolution reuses the WHISP-103 manifest resolver: local/archive sources
are scanned into the same ``{name: {version: deps}}`` registry shape,
then ``resolve_dependencies`` picks locked versions deterministically.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from whisper_lang.pkg.manifest import (
    ManifestError,
    ResolutionError,
    load_manifest,
    parse_manifest,
    resolve_dependencies,
    satisfies,
)


# One exception type for every package-resolution failure: the resolver's
# checksum/ZipSlip errors and the manifest resolver's errors are the same
# class so ``except ResolverError`` catches all of them.
ResolverError = ResolutionError


@dataclass
class ResolvedPackage:
    name: str
    version: str
    root: Path
    source: str  # dir path or archive path
    archive_sha256: str | None = None

    def to_dict(self) -> dict:
        return {"name": self.name, "version": self.version, "root": str(self.root),
                "source": self.source, "archive_sha256": self.archive_sha256}


def _tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            h.update(rel.encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def _zip_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_entry_safe(name: str) -> str:
    """Normalize a zip entry name; raise ResolverError on any escape."""
    norm = name.replace("\\", "/")
    p = PurePosixPath(norm)
    if p.is_absolute() or (len(norm) >= 2 and norm[1] == ":"):
        raise ResolverError([f"unsafe absolute zip entry: {name!r}"])
    parts = [part for part in norm.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ResolverError([f"ZipSlip entry escapes install dir: {name!r}"])
    return "/".join(parts)


class LocalDirectorySource:
    """Packages laid out as <root>/<name>/whisper.toml directories."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def candidates(self, name: str) -> dict[str, Path]:
        """version -> package root for every local copy of ``name``."""
        out: dict[str, Path] = {}
        base = self.root / name
        search = [base] if base.is_dir() else []
        if self.root.is_dir() and base.is_dir():
            search = [p for p in sorted(self.root.iterdir())
                      if p.is_dir() and (p / "whisper.toml").is_file()]
            search = [p for p in search if load_manifest(p / "whisper.toml").name == name]
        for pkg_root in search:
            manifest = load_manifest(pkg_root / "whisper.toml")
            if manifest.name == name:
                out[manifest.version] = pkg_root
        return out

    def registry(self) -> dict[str, dict[str, dict[str, str]]]:
        reg: dict[str, dict[str, dict[str, str]]] = {}
        if not self.root.is_dir():
            return reg
        for toml in sorted(self.root.rglob("whisper.toml")):
            try:
                m = load_manifest(toml)
            except ManifestError:
                continue
            reg.setdefault(m.name, {})[m.version] = dict(m.dependencies)
        return reg


class ArchiveSource:
    """Packages as .zip archives containing whisper.toml at their root."""

    def __init__(self, archives: list[str | Path]):
        self.archives = [Path(a) for a in archives]

    def _read_manifest(self, zf: zipfile.ZipFile) -> tuple[dict, str]:
        if "whisper.toml" not in zf.namelist():
            raise ResolverError(["archive has no whisper.toml at its root"])
        text = zf.read("whisper.toml").decode("utf-8")
        manifest = parse_manifest(text)
        return manifest.to_dict(), manifest.version

    def registry(self) -> dict[str, dict[str, dict[str, str]]]:
        reg: dict[str, dict[str, dict[str, str]]] = {}
        for archive in self.archives:
            if not archive.is_file():
                continue
            with zipfile.ZipFile(archive) as zf:
                data, _ = self._read_manifest(zf)
                pkg = data["package"]
                reg.setdefault(pkg["name"], {})[pkg["version"]] = dict(data.get("dependencies") or {})
        return reg


def install_archive(archive: str | Path, dest_dir: str | Path, *,
                    expected_sha256: str | None = None,
                    expected_name: str | None = None) -> ResolvedPackage:
    """Verify + safely extract a package zip into ``dest_dir``."""
    archive = Path(archive)
    if not archive.is_file():
        raise ResolverError([f"archive not found: {archive}"])
    digest = _zip_sha256(archive)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise ResolverError([f"archive checksum mismatch for {archive.name}: "
                             f"expected {expected_sha256}, got {digest}"])
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive) as zf:
            bad = zf.testzip()
            if bad is not None:
                raise ResolverError([f"corrupt zip entry (CRC): {bad}"])
            entries = [(info, _check_entry_safe(info.filename)) for info in zf.infolist()
                       if info.filename and not info.filename.endswith("/")]
            manifest_data, _ = ArchiveSource([])._read_manifest(zf)
            pkg_name = manifest_data["package"]["name"]
            if expected_name and pkg_name != expected_name:
                raise ResolverError([f"archive package is {pkg_name!r}, expected {expected_name!r}"])
            root = dest / pkg_name
            if root.exists():
                shutil.rmtree(root)
            root.mkdir(parents=True)
            for info, safe_rel in entries:
                target = root / safe_rel
                if not target.resolve().is_relative_to(root.resolve()):
                    raise ResolverError([f"ZipSlip: entry {info.filename!r} escapes install dir"])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info.filename))
    except zipfile.BadZipFile as exc:
        raise ResolverError([f"corrupt zip archive {archive.name}: {exc}"]) from exc
    except BaseException:
        pkg_root = dest / (manifest_data["package"]["name"] if 'manifest_data' in dir() else "")
        if 'pkg_name' in dir() and (dest / pkg_name).exists():
            shutil.rmtree(dest / pkg_name, ignore_errors=True)
        raise
    meta = {"name": pkg_name, "version": manifest_data["package"]["version"],
            "archive_sha256": digest, "tree_sha256": _tree_digest(root)}
    (root / ".whisper-pkg-meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ResolvedPackage(name=pkg_name, version=str(manifest_data["package"]["version"]),
                           root=root, source=str(archive), archive_sha256=digest)


def install_local(package_dir: str | Path, dest_dir: str | Path, *,
                  expected_name: str | None = None) -> ResolvedPackage:
    """Copy a local package directory into ``dest_dir`` with a meta record."""
    src = Path(package_dir)
    manifest = load_manifest(src / "whisper.toml")
    if expected_name and manifest.name != expected_name:
        raise ResolverError([f"package is {manifest.name!r}, expected {expected_name!r}"])
    dest = Path(dest_dir) / manifest.name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    meta = {"name": manifest.name, "version": manifest.version,
            "archive_sha256": None, "tree_sha256": _tree_digest(dest)}
    (dest / ".whisper-pkg-meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ResolvedPackage(name=manifest.name, version=manifest.version, root=dest,
                           source=str(src), archive_sha256=None)


def build_registry(sources: list) -> dict[str, dict[str, dict[str, str]]]:
    """Merge LocalDirectorySource/ArchiveSource registries (later wins per version)."""
    merged: dict[str, dict[str, dict[str, str]]] = {}
    for src in sources:
        for name, versions in src.registry().items():
            merged.setdefault(name, {}).update(versions)
    return merged


def resolve_with_sources(manifest, sources: list):
    """Resolve manifest dependencies against local/archive sources -> LockedPackages."""
    return resolve_dependencies(manifest, build_registry(sources))


def verify_installed_tree(root: str | Path) -> bool:
    """True iff the installed tree still matches its recorded tree digest."""
    root = Path(root)
    meta_path = root / ".whisper-pkg-meta.json"
    if not meta_path.is_file():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    # Digest excludes the meta file itself (written after hashing the tree).
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != ".whisper-pkg-meta.json":
            h.update(p.relative_to(root).as_posix().encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest() == meta.get("tree_sha256")
