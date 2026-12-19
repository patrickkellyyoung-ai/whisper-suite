"""Generate evidence-based v2 release notes and a reproducible SHA-256 manifest."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = {".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", "__pycache__",
                 ".venv", "venv", "node_modules", "target", "dist", "build"}
EXCLUDED_FILES = {"SHA256SUMS_V2.json", "RELEASE_NOTES_V2.md"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(root: Path) -> dict:
    """Hash regular project files, sorting paths for stable output."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"manifest root is not a directory: {root}")
    files = []
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root)
        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue
        if path.is_symlink() or not path.is_file() or path.name in EXCLUDED_FILES:
            continue
        files.append({"path": relative.as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return {"algorithm": "sha256", "root": ".", "file_count": len(files), "files": files}


def _version(root: Path) -> str:
    pyproject = root / "pyproject.toml"
    try:
        import tomllib
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        version = data.get("project", {}).get("version")
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read project version from {pyproject}: {exc}") from exc
    if not isinstance(version, str) or not version:
        raise ValueError(f"project.version missing from {pyproject}")
    return version


def render_release_notes(*, version: str, generated_at: str, manifest: dict) -> str:
    """Render release notes without making unverified support or benchmark claims."""
    if not version or not generated_at or not isinstance(manifest, dict):
        raise ValueError("version, generated_at, and manifest are required")
    return f"""# Whisper ATLAS v{version} — Release Notes

Generated: {generated_at}

## Release summary

This release packages the Whisper ATLAS local inference runtime, its Python and Rust components, model readers, backend interfaces, API surface, and tooling as represented by the files in this repository. The generated SHA-256 manifest records file paths, byte lengths, and content hashes for integrity checks.

## Runtime and compatibility

- Consult `COMPATIBILITY.md` for the latest recorded compatibility evidence. Only cells marked verified in that report are supported by that run; unavailable or untested configurations are not promoted here.
- Hardware-dependent CUDA/NVRTC capabilities require a compatible NVIDIA driver, runtime libraries, and device. CPU availability and backend support remain dependent on the installed native components and model format.
- Consult `reports/KNOWN_LIMITATIONS.md` for documented boundaries before choosing a model or backend.

## Verification and integrity

- SHA-256 manifest: `reports/SHA256SUMS_V2.json` ({manifest['file_count']} files; manifest does not hash itself or this generated release note).
- Regenerate from the project root with `python scripts/generate_v2_release_notes.py`.
- The manifest is an integrity aid, not a digital signature or a claim that every file was built or tested on every platform.

## Distribution checklist

Before publishing an artifact, run the project’s supported test suite on the target platform, review compatibility evidence and known limitations, and retain the resulting logs with the artifact. This document deliberately makes no unverified speed, model-coverage, or universal-hardware claim.
"""


def generate(root: Path = ROOT, *, generated_at: str | None = None) -> tuple[Path, Path]:
    root = Path(root).resolve()
    timestamp = generated_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    manifest = build_manifest(root)
    notes = render_release_notes(version=_version(root), generated_at=timestamp, manifest=manifest)
    report_dir = root / "reports"
    docs_dir = root / "docs"
    report_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = report_dir / "SHA256SUMS_V2.json"
    notes_path = docs_dir / "RELEASE_NOTES_V2.md"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    notes_path.write_text(notes, encoding="utf-8")
    return notes_path, manifest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate release notes and SHA-256 manifest")
    parser.add_argument("--root", type=Path, default=ROOT, help="ATLAS project root")
    args = parser.parse_args(argv)
    notes, manifest = generate(args.root)
    print(f"SILICON-149 PASS notes={notes.relative_to(args.root.resolve()).as_posix()} manifest={manifest.relative_to(args.root.resolve()).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
