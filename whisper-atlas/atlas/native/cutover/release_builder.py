"""Build a reproducible ATLAS v3 source release and SHA-256 manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RELEASE = "whisper-atlas-v3.0.0-source"
ROOT_FILES = ("LICENSE", "README.md", "pyproject.toml", "Cargo.toml", "Cargo.lock")
SOURCE_TYPES = {
    "atlas": {".py", ".rs", ".wgsl", ".cu", ".c", ".h", ".toml", ".metal", ".ptx"},
    "atlas_core": {".py", ".rs", ".wgsl", ".cu", ".c", ".h", ".toml", ".metal", ".ptx"},
    "dashboard": {".html", ".js", ".css", ".svg", ".png", ".ico"},
    "docs": {".md"},
}
EXCLUDED = {"__pycache__", "node_modules", "target", "venv", "state", "fixtures", "dist"}
METADATA = "MANIFEST.sha256.json"


def release_files(root: Path) -> list[Path]:
    root = root.resolve()
    files = []
    for name in ROOT_FILES:
        candidate = root / name
        if not candidate.is_file() or candidate.is_symlink():
            raise ValueError(f"Missing regular release file: {name}")
        files.append(candidate)
    for folder, suffixes in SOURCE_TYPES.items():
        base = root / folder
        if not base.is_dir() or base.is_symlink():
            raise ValueError(f"Missing regular release directory: {folder}")
        for directory, dirs, names in os.walk(base):
            parent = Path(directory)
            dirs[:] = [name for name in dirs if name not in EXCLUDED and not name.startswith(".")
                       and not (parent / name).is_symlink()]
            files.extend(parent / name for name in names
                         if not name.startswith(".") and Path(name).suffix in suffixes
                         and not (parent / name).is_symlink())
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def _copy_hash(source, destination=None) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    while chunk := source.read(1024 * 1024):
        digest.update(chunk)
        size += len(chunk)
        if destination is not None:
            destination.write(chunk)
    return digest.hexdigest(), size


def build_release(root: Path, output: Path) -> Path:
    root = root.resolve()
    files = release_files(root)
    output = output.resolve()
    if any(output.is_relative_to(root / name) for name in SOURCE_TYPES):
        raise ValueError("Output must be outside the release source directories")
    output.mkdir(parents=True, exist_ok=True)
    final = output / f"{RELEASE}.zip"
    if final.exists():
        raise FileExistsError(f"Release already exists: {final}")
    with tempfile.TemporaryDirectory(prefix=".release-", dir=output) as temp:
        staged = Path(temp) / final.name
        entries = {}
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                relative = path.relative_to(root).as_posix()
                member = zipfile.ZipInfo(f"{RELEASE}/{relative}")
                member.compress_type = zipfile.ZIP_DEFLATED
                with path.open("rb") as source, archive.open(member, "w") as destination:
                    digest, size = _copy_hash(source, destination)
                entries[relative] = {"sha256": digest, "bytes": size}
            manifest_member = zipfile.ZipInfo(f"{RELEASE}/{METADATA}")
            archive.writestr(manifest_member,
                             json.dumps({"release": RELEASE, "files": entries}, indent=2) + "\n")
        verify_release(staged)
        # Publish only the already verified file, without replacing an earlier release.
        os.link(staged, final)
    return final


def verify_release(path: Path) -> int:
    prefix = f"{RELEASE}/"
    metadata = prefix + METADATA
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read(metadata))
        entries = manifest["files"]
        if manifest["release"] != RELEASE or not isinstance(entries, dict) or not entries:
            raise ValueError("Invalid release manifest")
        expected = {metadata, *(prefix + name for name in entries)}
        if len(archive.namelist()) != len(expected) or set(archive.namelist()) != expected:
            raise ValueError("Archive members do not match the manifest")
        for name, info in entries.items():
            if "\\" in name or any(part in {"", ".", ".."} or ":" in part for part in name.split("/")):
                raise ValueError(f"Invalid release path: {name}")
            with archive.open(prefix + name) as member:
                digest, size = _copy_hash(member)
            if info != {"sha256": digest, "bytes": size}:
                raise ValueError(f"SHA-256 or size mismatch for {name}")
    return len(entries)


class ReleaseTests(unittest.TestCase):
    def test_build_real_checkout_reproducibly(self):
        with tempfile.TemporaryDirectory() as work:
            base = Path(work)
            first = build_release(ROOT, base / "first")
            second = build_release(ROOT, base / "second")
            with first.open("rb") as a, second.open("rb") as b:
                self.assertEqual(_copy_hash(a), _copy_hash(b))
            count = verify_release(first)
            with zipfile.ZipFile(first) as archive:
                names = archive.namelist()
                self.assertIn(f"{RELEASE}/atlas/native/cutover/atlas_v3_cli.py", names)
                self.assertFalse(any("/__pycache__/" in name or name.endswith(".gguf") for name in names))
            with self.assertRaises(FileExistsError):
                build_release(ROOT, first.parent)
            print(f"Verified {count} SHA-256 entries in two byte-identical source releases.")

    def test_valid_zip_with_changed_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            archive_path = Path(work) / "changed.zip"
            original = b"abc"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(f"{RELEASE}/README.md", b"abd")
                archive.writestr(f"{RELEASE}/{METADATA}", json.dumps({
                    "release": RELEASE,
                    "files": {"README.md": {"sha256": hashlib.sha256(original).hexdigest(), "bytes": 3}},
                }))
            with self.assertRaisesRegex(ValueError, "SHA-256 or size mismatch"):
                verify_release(archive_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", type=Path, metavar="OUTPUT_DIRECTORY")
    mode.add_argument("--verify", type=Path, metavar="ZIP")
    args = parser.parse_args(argv)
    try:
        if args.build:
            path = build_release(ROOT, args.build)
            with path.open("rb") as stream:
                sha256, _ = _copy_hash(stream)
            print(f"{sha256}  {path}")
        elif args.verify:
            print(f"Verified {verify_release(args.verify)} release files.")
        else:
            result = unittest.TextTestRunner(verbosity=2).run(
                unittest.defaultTestLoader.loadTestsFromTestCase(ReleaseTests)
            )
            if not result.wasSuccessful():
                return 1
            print("ATLAS3_197_R2_OK")
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(f"ATLAS release: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
