"""WHISP-641: native .exe embedded asset bundler (``embed_file("assets/...")``).

Assets are packed into one deterministic binary bundle (``WEMB1``):
entries sorted by archive name, each with its own CRC32 and optional
zlib compression (chosen only when smaller).  At build time the
bundler writes the bundle next to (or into) the shipped binary; at
runtime :func:`embed_file` resolves names from the registered bundle
with no filesystem access:

>>> bundle = AssetBundle()
... bundle.add_bytes("assets/hello.txt", b"hi")
... bundle.write("app.assets")
... assets = EmbeddedAssets.open("app.assets")
... embed_file("assets/hello.txt", assets=assets)
b'hi'

Archive names are POSIX relative paths: absolute names, ``..``
components and drive letters are rejected at add time, and
:meth:`EmbeddedAssets.extract_all` re-validates before writing so a
hand-crafted malicious bundle cannot escape its destination.
"""
from __future__ import annotations

import fnmatch
import struct
import zlib
from pathlib import Path, PurePosixPath
from typing import Iterable, Optional, Union

__all__ = [
    "AssetBundle", "EmbeddedAssets", "EmbedError", "embed_file",
    "embed_text", "build_bundle", "MAGIC",
]

MAGIC = b"WEMB1\x00"


class EmbedError(RuntimeError):
    pass


def _validate_arcname(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise EmbedError(f"asset name must be a non-empty string, got {name!r}")
    normalized = name.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or (len(normalized) >= 2 and normalized[1] == ":"):
        raise EmbedError(f"asset name must be relative: {name!r}")
    if "//" in normalized or any(part in ("..", "") for part in path.parts):
        raise EmbedError(f"asset name contains an empty or '..' component: {name!r}")
    normalized = "/".join(path.parts)
    if not normalized:
        raise EmbedError(f"asset name must name a file: {name!r}")
    return normalized


class AssetBundle:
    """Builder for a WEMB1 archive."""

    def __init__(self):
        self._entries: dict = {}   # arcname -> bytes

    def add_bytes(self, arcname: str, data: bytes) -> str:
        name = _validate_arcname(arcname)
        if name in self._entries:
            raise EmbedError(f"duplicate asset name: {name}")
        self._entries[name] = bytes(data)
        return name

    def add_text(self, arcname: str, text: str) -> str:
        return self.add_bytes(arcname, str(text).encode("utf-8"))

    def add_file(self, fs_path: Union[str, Path], arcname: Optional[str] = None) -> str:
        source = Path(fs_path)
        if not source.is_file():
            raise EmbedError(f"asset source not found: {source}")
        return self.add_bytes(arcname or source.name, source.read_bytes())

    def add_directory(self, root: Union[str, Path], include: Iterable[str] = ("*",)) -> list:
        base = Path(root)
        if not base.is_dir():
            raise EmbedError(f"asset directory not found: {base}")
        added = []
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(base).as_posix()
            if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(path.name, pat)
                   for pat in include):
                added.append(self.add_bytes(rel, path.read_bytes()))
        return added

    def names(self) -> list:
        return sorted(self._entries)

    def to_bytes(self) -> bytes:
        out = bytearray()
        out += MAGIC
        out += struct.pack("<I", len(self._entries))
        for name in sorted(self._entries):
            data = self._entries[name]
            compressed = zlib.compress(data, 9)
            flag = 1 if len(compressed) < len(data) else 0
            blob = compressed if flag else data
            name_bytes = name.encode("utf-8")
            out += struct.pack("<I", len(name_bytes)) + name_bytes
            out += struct.pack("<BII", flag, len(blob), zlib.crc32(data) & 0xFFFFFFFF)
            out += blob
        return bytes(out)

    def write(self, path: Union[str, Path]) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_bytes())
        return str(p)


class EmbeddedAssets:
    """Read-side view over a WEMB1 bundle (bytes or file)."""

    def __init__(self, entries: dict):
        self._entries = entries  # name -> bytes (verified on parse)

    # -- parsing --
    @classmethod
    def from_bytes(cls, data: bytes) -> "EmbeddedAssets":
        data = bytes(data)
        if len(data) < len(MAGIC) + 4 or not data.startswith(MAGIC):
            raise EmbedError("not a WEMB1 bundle (bad magic)")
        pos = len(MAGIC)
        try:
            (count,) = struct.unpack_from("<I", data, pos)
            pos += 4
            entries: dict = {}
            for _ in range(count):
                (name_len,) = struct.unpack_from("<I", data, pos)
                pos += 4
                name = data[pos:pos + name_len].decode("utf-8")
                pos += name_len
                flag, blob_len, crc = struct.unpack_from("<BII", data, pos)
                pos += 9
                blob = data[pos:pos + blob_len]
                if len(blob) != blob_len:
                    raise EmbedError(f"truncated bundle at entry {name!r}")
                pos += blob_len
                raw = zlib.decompress(blob) if flag == 1 else blob
                if zlib.crc32(raw) & 0xFFFFFFFF != crc:
                    raise EmbedError(f"CRC mismatch for asset {name!r} (corrupt bundle)")
                if flag not in (0, 1):
                    raise EmbedError(f"unknown compression flag {flag} for {name!r}")
                entries[name] = raw
        except (struct.error, UnicodeDecodeError, zlib.error) as exc:
            raise EmbedError(f"corrupt WEMB1 bundle: {exc}") from exc
        return cls(entries)

    @classmethod
    def open(cls, path: Union[str, Path]) -> "EmbeddedAssets":
        p = Path(path)
        if not p.is_file():
            raise EmbedError(f"asset bundle not found: {p}")
        return cls.from_bytes(p.read_bytes())

    # -- access --
    def names(self) -> list:
        return sorted(self._entries)

    def exists(self, name: str) -> bool:
        return _validate_arcname(name) in self._entries

    def get(self, name: str) -> bytes:
        key = _validate_arcname(name)
        if key not in self._entries:
            raise EmbedError(
                f"asset {name!r} not in bundle (have {self.names()})")
        return self._entries[key]

    def get_text(self, name: str, encoding: str = "utf-8") -> str:
        return self.get(name).decode(encoding)

    def __contains__(self, name: str) -> bool:
        try:
            return _validate_arcname(name) in self._entries
        except EmbedError:
            return False

    def __len__(self) -> int:
        return len(self._entries)

    def extract_all(self, dest: Union[str, Path]) -> list:
        """Write every asset under `dest`, re-validating names so a
        crafted bundle cannot escape via ``../`` or absolute paths."""
        base = Path(dest)
        written = []
        for name in self.names():
            safe = _validate_arcname(name)  # raises on traversal names
            target = base / safe
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self._entries[name])
            written.append(str(target))
        return written


_active: Optional[EmbeddedAssets] = None


def _set_active(assets: EmbeddedAssets) -> None:
    global _active
    _active = assets


def embed_file(name: str, assets: Optional[EmbeddedAssets] = None) -> bytes:
    """``embed_file("assets/...")`` runtime lookup.

    Uses the explicitly passed bundle, else the bundle registered via
    the shipped-binary bootstrap (``_set_active``); raises EmbedError
    when neither exists or the asset is missing.
    """
    bundle = assets if assets is not None else _active
    if bundle is None:
        raise EmbedError(
            "no embedded asset bundle registered; link one via the "
            "packager bootstrap or pass assets=")
    return bundle.get(name)


def embed_text(name: str, assets: Optional[EmbeddedAssets] = None,
               encoding: str = "utf-8") -> str:
    return embed_file(name, assets=assets).decode(encoding)


def build_bundle(source_dir: Union[str, Path], out_path: Union[str, Path],
                 include: Iterable[str] = ("*",)) -> EmbeddedAssets:
    """Pack a directory tree into a bundle file; returns the reader."""
    bundle = AssetBundle()
    bundle.add_directory(source_dir, include=include)
    bundle.write(out_path)
    return EmbeddedAssets.open(out_path)
