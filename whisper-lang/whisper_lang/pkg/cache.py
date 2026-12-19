"""Verified content-addressed archives for online/offline package installers.

This component resolves archive bytes; unpacking and dependency resolution belong
to the package installer. Offline resolution never invokes a download callback.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from whisper_lang.stdlib.lockfile_lib import FileLock


class CacheMiss(FileNotFoundError):
    pass


class CacheIntegrityError(ValueError):
    pass


def _digest(checksum: str) -> str:
    if not isinstance(checksum, str):
        raise TypeError("checksum must be a SHA-256 string")
    digest = checksum.removeprefix("sha256:")
    if not re.fullmatch("[0-9a-fA-F]{64}", digest):
        raise ValueError("checksum must contain exactly 64 SHA-256 hex digits")
    return digest.lower()


class PackageCache:
    def __init__(self, root: str | Path, *, max_bytes: int = 128 * 1024 * 1024):
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        self.root = Path(root).resolve()
        self.max_bytes = max_bytes
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        return self.root / (digest + ".archive")

    def _stream(self, source: Path, output=None) -> str:
        digest, size = hashlib.sha256(), 0
        if source.is_symlink():
            raise CacheIntegrityError("package archive cannot be a symlink")
        with source.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                size += len(block)
                if size > self.max_bytes:
                    raise CacheIntegrityError("package archive exceeds byte limit")
                digest.update(block)
                if output is not None:
                    output.write(block)
        if size == 0:
            raise CacheIntegrityError("package archive is empty")
        return digest.hexdigest()

    def get(self, checksum: str) -> Path:
        digest = _digest(checksum)
        path = self._path(digest)
        try:
            actual = self._stream(path)
        except FileNotFoundError as exc:
            raise CacheMiss(f"archive is not cached: {digest}") from exc
        if actual != digest:
            raise CacheIntegrityError(f"cached archive checksum mismatch: {digest}")
        return path

    def store(self, source: str | Path, checksum: str) -> Path:
        digest = _digest(checksum)
        destination = self._path(digest)
        with FileLock(self.root / (digest + ".lock"), timeout=10):
            fd, name = tempfile.mkstemp(prefix=".cache-", dir=self.root)
            temporary = Path(name)
            try:
                with os.fdopen(fd, "wb") as output:
                    actual = self._stream(Path(source), output)
                    if actual != digest:
                        raise CacheIntegrityError("downloaded archive checksum mismatch")
                    output.flush()
                    os.fsync(output.fileno())
                if destination.exists() or destination.is_symlink():
                    return self.get(digest)
                os.replace(temporary, destination)
                return self.get(digest)
            finally:
                temporary.unlink(missing_ok=True)

    def resolve(self, checksum: str, *, offline: bool = False,
                download: Callable[[], str | Path] | None = None) -> Path:
        if type(offline) is not bool:
            raise ValueError("offline must be boolean")
        if download is not None and not callable(download):
            raise TypeError("download must be callable")
        digest = _digest(checksum)
        try:
            return self.get(digest)
        except CacheMiss:
            if offline:
                raise CacheMiss(f"offline archive is unavailable: {digest}") from None
            if download is None:
                raise CacheMiss(f"archive unavailable and no downloader was provided: {digest}") from None
        return self.store(download(), digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checksum")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    cache = PackageCache(args.root)
    if args.source is not None:
        if args.offline:
            parser.error("--source cannot be combined with --offline")
        print(cache.store(args.source, args.checksum))
    else:
        print(cache.resolve(args.checksum, offline=args.offline))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
