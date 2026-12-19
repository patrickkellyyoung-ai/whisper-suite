"""Build a reproducible source release of Whisper ATLAS v2 pure silicon.

The archive contains project-owned Python/Rust sources, user documentation,
and integrity metadata. It deliberately excludes model weights, virtualenvs,
build trees, generated caches, and any bundled llama-server executable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = frozenset({
    ".git", ".pytest_cache", "__pycache__", ".mypy_cache", ".ruff_cache",
    ".venv", "venv", "node_modules", "target", "dist", "build", ".atlas_ptx_cache",
})
EXCLUDED_SUFFIXES = frozenset({
    ".pyc", ".pyo", ".dll", ".pyd", ".so", ".dylib", ".exe", ".gguf",
    ".safetensors", ".pt", ".pth", ".bin", ".onnx", ".zip",
})
EXCLUDED_NAMES = frozenset({
    "llama-server", "llama-server.exe", "llama.cpp", "sha256sums_v2.json",
    "package-manifest.json", "release-manifest.json",
})
ALLOWED_SUFFIXES = frozenset({
    ".py", ".rs", ".toml", ".lock", ".md", ".txt", ".json", ".yaml",
    ".yml", ".js", ".css", ".html", ".svg", ".wh", ".sh", ".ps1",
})
MANIFEST_NAME = "release-manifest.json"


class PackageError(ValueError):
    """Invalid package input or an unsafe/incomplete release archive."""


@dataclass(frozen=True)
class PackageResult:
    archive: Path
    sidecar_manifest: Path
    file_count: int
    sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_excluded(path: Path, relative: Path) -> bool:
    if any(part.casefold() in EXCLUDED_DIRS for part in relative.parts):
        return True
    name = path.name.casefold()
    if name in EXCLUDED_NAMES or path.suffix.casefold() in EXCLUDED_SUFFIXES:
        return True
    return path.suffix.casefold() not in ALLOWED_SUFFIXES


def _collect_tree(root: Path, relative: str) -> list[tuple[Path, str]]:
    base = root / relative
    if not base.exists():
        return []
    if not base.is_dir():
        raise PackageError(f"release source is not a directory: {relative}")
    selected = []
    for path in base.rglob("*"):
        rel = path.relative_to(root)
        if path.is_symlink() or not path.is_file() or _is_excluded(path, rel):
            continue
        selected.append((path, rel.as_posix()))
    return selected


def collect_release_files(root: Path = ROOT) -> list[tuple[Path, str]]:
    """Select project source and documentation without scanning build/model data."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise PackageError(f"release root is not a directory: {root}")
    files: dict[str, Path] = {}

    for name in ("README.md", "LICENSE", "COMPATIBILITY.md", "COMPATIBILITY.json",
                 "pyproject.toml", "Cargo.toml", "Cargo.lock"):
        candidate = root / name
        if candidate.is_file() and not candidate.is_symlink():
            files[candidate.relative_to(root).as_posix()] = candidate

    for tree in ("atlas", "dashboard", "examples"):
        for path, relative in _collect_tree(root, tree):
            files[relative] = path

    rust_manifest = root / "atlas_core" / "Cargo.toml"
    if rust_manifest.is_file():
        files["atlas_core/Cargo.toml"] = rust_manifest
        for path, relative in _collect_tree(root, "atlas_core/src"):
            files[relative] = path

    for name in (
        "docs/PURE_SILICON.md", "docs/CROSS_GPU_PURE_SILICON.md",
        "docs/CUDA_KERNELS.md", "docs/RELEASE_NOTES_V2.md",
        "reports/KNOWN_LIMITATIONS.md", "reports/COMPATIBILITY.md",
    ):
        candidate = root / name
        if candidate.is_file() and not candidate.is_symlink():
            files[name] = candidate

    for name in ("scripts/install_atlas_cli.py", "scripts/build_atlas_core.py",
                 "scripts/generate_v2_release_notes.py", "scripts/package_atlas_v2_silicon.py"):
        candidate = root / name
        if candidate.is_file() and not candidate.is_symlink():
            files[name] = candidate

    selected = sorted(((path, name) for name, path in files.items()), key=lambda row: row[1].casefold())
    if not any(name.startswith("atlas/") for _, name in selected):
        raise PackageError("release selection contains no atlas Python package")
    if not any(name.startswith("atlas_core/src/") for _, name in selected):
        raise PackageError("release selection contains no atlas_core Rust source")
    for _, name in selected:
        if Path(name).name.casefold() in EXCLUDED_NAMES or Path(name).suffix.casefold() in EXCLUDED_SUFFIXES:
            raise PackageError(f"forbidden runtime asset selected: {name}")
    return selected


def _manifest(root: Path, files: Iterable[tuple[Path, str]], version: str) -> dict:
    records = []
    for path, relative in files:
        records.append({
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return {
        "schema": "whisper-atlas-pure-silicon-release/v1",
        "release_version": version,
        "algorithm": "sha256",
        "file_count": len(records),
        "contains_model_weights": False,
        "contains_llama_server": False,
        "files": records,
    }


def _zipinfo(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    return info


def verify_archive(archive: Path, *, expected_manifest: dict | None = None) -> dict:
    """Validate the ZIP CRCs, member safety, and per-file SHA-256 manifest."""
    archive = Path(archive)
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            bad = zf.testzip()
            if bad:
                raise PackageError(f"archive CRC failed for {bad}")
            names = zf.namelist()
            if len(names) != len(set(names)):
                raise PackageError("archive contains duplicate member paths")
            if any(name.startswith(("/", "\\")) or ".." in Path(name).parts for name in names):
                raise PackageError("archive contains an unsafe path")
            if any((Path(name).name.casefold() in EXCLUDED_NAMES and name != MANIFEST_NAME)
                   or Path(name).suffix.casefold() in EXCLUDED_SUFFIXES for name in names):
                raise PackageError("archive contains a forbidden executable, model, or build artifact")
            try:
                manifest = json.loads(zf.read(MANIFEST_NAME))
            except (KeyError, json.JSONDecodeError) as exc:
                raise PackageError("archive has no valid release manifest") from exc
            if expected_manifest is not None and manifest != expected_manifest:
                raise PackageError("embedded release manifest differs from the expected manifest")
            records = manifest.get("files")
            if not isinstance(records, list) or manifest.get("file_count") != len(records):
                raise PackageError("manifest file list/count is invalid")
            if set(names) != {row.get("path") for row in records} | {MANIFEST_NAME}:
                raise PackageError("archive members do not match the manifest")
            for record in records:
                name = record.get("path")
                data = zf.read(name)
                if len(data) != record.get("bytes") or hashlib.sha256(data).hexdigest() != record.get("sha256"):
                    raise PackageError(f"manifest integrity check failed for {name}")
            if manifest.get("contains_llama_server") is not False:
                raise PackageError("release manifest does not affirm llama-server exclusion")
            return manifest
    except (OSError, zipfile.BadZipFile) as exc:
        if isinstance(exc, PackageError):
            raise
        raise PackageError(f"cannot verify archive {archive}: {exc}") from exc


def build_package(root: Path = ROOT, output: Path | None = None, *, version: str = "2.0.0") -> PackageResult:
    """Create and self-verify a deterministic source ZIP plus manifest sidecar."""
    root = Path(root).resolve()
    if not version or any(ch in version for ch in "\\/:\0"):
        raise PackageError("version must be a non-empty path-safe string")
    output = Path(output) if output is not None else root / "dist" / f"whisper-atlas-v{version}-pure-silicon.zip"
    if not output.is_absolute():
        output = (root / output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    files = collect_release_files(root)
    if output.resolve() == root or output.resolve() in {path.resolve() for path, _ in files}:
        raise PackageError("archive output cannot replace a release source file or project root")
    manifest = _manifest(root, files, version)
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    sidecar = output.with_suffix(output.suffix + ".manifest.json")
    if sidecar.resolve() in {path.resolve() for path, _ in files}:
        raise PackageError("sidecar path would overwrite a release source file")
    try:
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for path, relative in files:
                zf.writestr(_zipinfo(relative), path.read_bytes())
            zf.writestr(_zipinfo(MANIFEST_NAME), manifest_bytes)
        verified = verify_archive(output, expected_manifest=manifest)
        sidecar.write_bytes(manifest_bytes)
        if json.loads(sidecar.read_text(encoding="utf-8")) != verified:
            raise PackageError("sidecar manifest differs from verified archive manifest")
    except Exception:
        try:
            output.unlink()
        except FileNotFoundError:
            pass
        raise
    return PackageResult(output, sidecar, len(files), sha256_file(output))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--version", default="2.0.0")
    args = parser.parse_args(argv)
    result = build_package(args.root, args.out, version=args.version)
    print(f"SILICON_144_PASS archive={result.archive} files={result.file_count} sha256={result.sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
