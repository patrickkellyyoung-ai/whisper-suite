"""Reproducible, checksummed compiler/CLI/stdlib source package, independent of the IDE."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "whisper-package.json"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _snapshot(source: Path) -> dict[str, bytes]:
    required = [
        source / "whisper_lang" / "__init__.py",
        source / "whisper_lang" / "cli" / "main.py",
        source / "whisper_lang" / "runtime" / "env.py",
        source / "scripts" / "install_whisper_cli.py",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"required standalone compiler source missing: {path}")
    paths = list((source / "whisper_lang").rglob("*.py"))
    paths.append(source / "scripts" / "install_whisper_cli.py")
    for directory in (source / "whisper_core",):
        if directory.exists():
            paths.extend((directory / "src").rglob("*.rs"))
            paths.extend(directory.glob("Cargo.toml"))
    paths.extend(path for path in (source / "Cargo.toml", source / "Cargo.lock") if path.is_file())
    contents = {}
    for path in sorted(set(paths)):
        if path.is_symlink() or not path.resolve().is_relative_to(source):
            raise ValueError(f"package source must not link outside the source tree: {path}")
        contents[path.relative_to(source).as_posix()] = path.read_bytes()
    contents["PACKAGING.txt"] = (
        "Whisper standalone compiler, CLI and standard library source package.\n"
        "No IDE, private compiler copy, Python executable or native toolchain is bundled.\n"
        "Requires Python 3.12+; native/Rust builds additionally require their documented toolchains.\n"
        "Some optional standard-library modules require their normal third-party dependencies.\n"
        "Extract into a permanent folder, then run:\n"
        "  python scripts\\install_whisper_cli.py --install\n"
        "Open a new terminal and run whisper --version. Keep Python and this source tree installed.\n"
        "whisper-package.json hashes every payload member. This is a source distribution,\n"
        "not a claim of a self-contained native executable or an Alpha release sign-off.\n"
    ).encode("utf-8")
    return contents


def verify_package(path: Path | str) -> dict:
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)) or sum(info.file_size for info in infos) > 256 * 1024 * 1024:
            raise ValueError("package has duplicate members or exceeds the 256 MiB verification bound")
        for name in names:
            parts = PurePosixPath(name)
            if parts.is_absolute() or ".." in parts.parts or "\\" in name or ":" in name:
                raise ValueError("package contains an unsafe member name")
        if MANIFEST not in names:
            raise ValueError("package manifest missing")
        manifest = json.loads(archive.read(MANIFEST))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
            raise ValueError("package manifest schema invalid")
        records = manifest["files"]
        if set(names) != set(records) | {MANIFEST}:
            raise ValueError("archive members do not match the manifest")
        for name, record in records.items():
            if not isinstance(record, dict):
                raise ValueError("package member record invalid")
            data = archive.read(name)
            if len(data) != record.get("size") or _digest(data) != record.get("sha256"):
                raise ValueError(f"package checksum/size mismatch: {name}")
        return manifest


def package_compiler(output: Path | str, *, source_root: Path | str = ROOT) -> dict:
    source = Path(source_root).resolve(strict=True)
    contents = _snapshot(source)
    manifest = {
        "format": 1,
        "distribution": "standalone-source",
        "python_minimum": "3.12",
        "ide_included": False,
        "files": {name: {"size": len(data), "sha256": _digest(data)}
                  for name, data in sorted(contents.items())},
    }
    contents[MANIFEST] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=output.name + ".", suffix=".part",
                                     dir=output.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, data in sorted(contents.items()):
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o644 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, data, compresslevel=9)
        verify_package(staging)
        os.replace(staging, output)
    finally:
        if staging.exists():
            staging.unlink()
    return {
        "output": str(output),
        "sha256": _digest(output.read_bytes()),
        "bytes": output.stat().st_size,
        "payload_files": len(manifest["files"]),
        "distribution": manifest["distribution"],
        "ide_included": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "whisper-compiler-source.zip")
    parser.add_argument("--source-root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(package_compiler(args.output, source_root=args.source_root), indent=2))
    print("WHISP_170_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
