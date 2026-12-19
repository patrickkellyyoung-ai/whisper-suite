"""Generate local release notes and SHA256SUMS from explicit real artifacts."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from whisper_lang.stdlib.fs import Err
from whisper_lang.stdlib.fs_v2 import write_atomic


@dataclass(frozen=True)
class Artifact:
    name: str
    size: int
    sha256: str


def hash_artifact(path: str | Path) -> Artifact:
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"artifact must not be a symlink: {path}")
    if any(c in path.name for c in "\r\n\\") or any(ord(c) < 32 for c in path.name):
        raise ValueError("artifact filename cannot contain control characters or backslashes")
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
        after = os.fstat(stream.fileno())
    current = path.stat()
    signature = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if signature(before) != signature(after) or signature(after) != signature(current) or size != after.st_size:
        raise RuntimeError(f"artifact changed during hashing: {path}")
    if size == 0:
        raise ValueError(f"artifact is empty: {path}")
    return Artifact(path.name, size, digest.hexdigest())


def generate_release(artifacts, output_dir: str | Path, *, version: str = "v1.0.0",
                     summary: str = "Artifacts were hashed locally; no publication or installation was performed."):
    if not isinstance(version, str) or not re.fullmatch(r"v?\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?", version):
        raise ValueError("version must be a semantic version")
    if not isinstance(summary, str) or not summary.strip() or "\0" in summary:
        raise ValueError("summary must be nonempty text without NUL")
    if isinstance(artifacts, (str, bytes, Path)):
        raise TypeError("artifacts must be an iterable of paths")
    paths = list(artifacts)
    if not paths:
        raise ValueError("at least one real artifact is required")
    output = Path(output_dir).resolve()
    destinations = (output / "SHA256SUMS", output / "RELEASE_NOTES.md")
    if any(Path(path).resolve() in destinations for path in paths):
        raise ValueError("output would overwrite an input artifact")
    entries = sorted((hash_artifact(path) for path in paths), key=lambda entry: entry.name)
    if len({entry.name.casefold() for entry in entries}) != len(entries):
        raise ValueError("artifact basenames must be unique ignoring case")
    manifest = "".join(f"{entry.sha256}  {entry.name}\n" for entry in entries)
    notes = [f"# Whisper {version}", "", summary.strip(), "", "## Verified artifacts", "",
             "| Artifact | Bytes | SHA-256 |", "| --- | ---: | --- |"]
    for entry in entries:
        label = re.sub(r"([\\`*_{}\[\]()#+.!|<>])", r"\\\1", entry.name)
        notes.append(f"| [{label}]({quote(entry.name, safe='')}) | {entry.size} | `{entry.sha256}` |")
    notes.extend(["", "Validate each downloaded artifact against `SHA256SUMS` before use.",
                  "On PowerShell: `Get-FileHash -Algorithm SHA256 <artifact>`.",
                  "On Linux: `sha256sum -c SHA256SUMS`.", ""])
    for destination, content in zip(destinations, (manifest, "\n".join(notes))):
        result = write_atomic(destination, content)
        if isinstance(result, Err):
            raise OSError(f"release output failed: {result.error}")
    return destinations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--version", default="v1.0.0")
    parser.add_argument("--summary", default="Artifacts were hashed locally; no publication or installation was performed.")
    args = parser.parse_args(argv)
    for path in generate_release(args.artifacts, args.output, version=args.version, summary=args.summary):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
