"""Build a portable APEX Studio v2 source bundle and SHA-256 manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
RELEASE_VERSION = "2.0.0"
ROOT_FILES = ("LICENSE", "README.md", "pyproject.toml")
SOURCE_TYPES = {"apex": {".py"}, "ui": {".html", ".js", ".css", ".svg", ".png"}}


def _sources(root: Path) -> list[Path]:
    sources = [root / name for name in ROOT_FILES]
    required = sources + [root / "apex" / "__main__.py", root / "ui" / "index.html"]
    for path in required:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Missing or nonlocal release input: {path}")
    for name, extensions in SOURCE_TYPES.items():
        for directory, subdirs, files in os.walk(root / name):
            folder = Path(directory)
            subdirs[:] = sorted(
                child for child in subdirs
                if child.isidentifier() and child not in {"__pycache__", "tests", "fixtures"}
                and not (folder / child).is_symlink()
            )
            for name in files:
                path = folder / name
                if (path.suffix.lower() in extensions and not path.is_symlink()
                        and path.resolve().is_relative_to(root)
                        and not name.startswith((".", "test_", "_test_"))):
                    sources.append(path)
    return sorted(sources, key=lambda source: source.relative_to(root).as_posix())


def _write(bundle: ZipFile, name: str, data: bytes) -> None:
    entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    entry.compress_type = ZIP_DEFLATED
    entry.create_system = 3
    entry.external_attr = 0o100644 << 16
    bundle.writestr(entry, data)


def build_release(source: Path, destination: Path) -> dict:
    root = source.resolve(strict=True)
    if destination.suffix != ".zip":
        raise ValueError("Release destination must be a ZIP file")
    sources = _sources(root)
    destination.parent.mkdir(exist_ok=True, parents=True)
    records = []
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        pending = Path(handle.name)
    try:
        with ZipFile(pending, "w") as bundle:
            for path in sources:
                name = path.relative_to(root).as_posix()
                data = path.read_bytes()
                _write(bundle, name, data)
                records.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            manifest = {
                "package": "whisper-apex-studio", "release": RELEASE_VERSION,
                "format": 1, "files": records,
            }
            _write(bundle, "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
        os.replace(pending, destination)
    finally:
        pending.unlink(missing_ok=True)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write the real source bundle to this ZIP")
    args = parser.parse_args()
    if args.out:
        result = build_release(ROOT, args.out)
        print(f"Built {args.out} with {len(result['files'])} checksummed files")
        return 0

    import pytest

    tests = Path(__file__).with_name("test_apex2_119_release.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("APEX2-119-R2 RELEASE BUNDLE PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
