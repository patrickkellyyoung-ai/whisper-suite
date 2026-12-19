"""WHISP-301: std.fs v2 — glob, walk, atomic write, copy, move.

Extends the v1 Result-based filesystem API (``whisper_lang.stdlib.fs``)
with the everyday operations v2 programs need, in the same
``Ok``/``Err(FsError)`` idiom: deterministic sorted ``glob``/``walk``,
crash-safe ``write_atomic`` (temp file in the destination directory +
fsync + ``os.replace``; the original file is untouched on any failure),
recursive ``copy``/``move``, ``mkdir_p``, and ``size`` (file bytes, or
recursive totals for directories). Glob patterns that escape their root
via ``..`` are rejected instead of being followed.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from whisper_lang.stdlib.fs import Err, FsError, Ok, Result


@dataclass(frozen=True)
class WalkEntry:
    rel_path: str
    is_dir: bool
    size: int


def _err(code: str, message: str) -> Err:
    return Err(FsError(code, message))


def _within(root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def glob(pattern: str, root: str | Path = ".") -> Result[list[str]]:
    """Sorted paths (relative to ``root``) matching a glob pattern."""
    root_p = Path(root)
    if not root_p.is_dir():
        return _err("ENOENT", f"glob root not found: {root}")
    parts = Path(pattern.replace("\\", "/")).parts
    if Path(pattern).is_absolute() or pattern.startswith(("/", "\\")) or ".." in parts:
        return _err("EINVAL", f"glob pattern escapes its root: {pattern!r}")
    try:
        matches = sorted(p.relative_to(root_p).as_posix()
                         for p in root_p.glob(pattern) if p.is_file())
    except (ValueError, RuntimeError) as exc:
        return _err("EINVAL", f"invalid glob pattern {pattern!r}: {exc}")
    for rel in matches:
        if not _within(root_p, root_p / rel):
            return _err("EINVAL", f"glob match escapes root: {rel!r}")
    return Ok(matches)


def walk(root: str | Path) -> Result[list[WalkEntry]]:
    """Deterministic recursive listing: sorted WalkEntry(rel, is_dir, size)."""
    root_p = Path(root)
    if not root_p.is_dir():
        return _err("ENOENT", f"walk root not found: {root}")
    entries: list[WalkEntry] = []
    for dirpath, dirnames, filenames in os.walk(root_p):
        dirnames.sort()
        base = Path(dirpath)
        for d in dirnames:
            entries.append(WalkEntry((base / d).relative_to(root_p).as_posix(), True, 0))
        for name in sorted(filenames):
            fp = base / name
            entries.append(WalkEntry(fp.relative_to(root_p).as_posix(), False,
                                     fp.stat().st_size))
    entries.sort(key=lambda e: e.rel_path)
    return Ok(entries)


def write_atomic(path: str | Path, content: str | bytes) -> Result[int]:
    """Write via temp file + fsync + os.replace; original survives any failure."""
    target = Path(path)
    data = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".atomic-", dir=str(target.parent))
    except OSError as exc:
        return _err("EIO", str(exc))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except OSError as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return _err("EIO", str(exc))
    return Ok(len(data))


def copy(src: str | Path, dst: str | Path) -> Result[str]:
    """Copy a file or directory tree to ``dst`` (atomically for files)."""
    src_p, dst_p = Path(src), Path(dst)
    if not src_p.exists():
        return _err("ENOENT", f"copy source not found: {src}")
    try:
        if src_p.is_dir():
            if dst_p.exists():
                shutil.rmtree(dst_p)
            shutil.copytree(src_p, dst_p)
            return Ok(str(dst_p))
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".copy-", dir=str(dst_p.parent))
        try:
            with os.fdopen(fd, "wb") as out, src_p.open("rb") as inp:
                shutil.copyfileobj(inp, out)
                out.flush()
                os.fsync(out.fileno())
            shutil.copystat(src_p, tmp_name)
            os.replace(tmp_name, dst_p)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return Ok(str(dst_p))
    except OSError as exc:
        return _err("EIO", str(exc))


def move(src: str | Path, dst: str | Path) -> Result[str]:
    """Move a file/tree to ``dst`` (into it if ``dst`` is an existing directory)."""
    src_p, dst_p = Path(src), Path(dst)
    if not src_p.exists():
        return _err("ENOENT", f"move source not found: {src}")
    target = dst_p / src_p.name if dst_p.is_dir() else dst_p
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(src_p, target)
        except OSError:  # cross-device fallback
            copied = copy(src_p, target)
            if copied.is_err():
                return copied
            if src_p.is_dir():
                shutil.rmtree(src_p)
            else:
                src_p.unlink()
        return Ok(str(target))
    except OSError as exc:
        return _err("EIO", str(exc))


def mkdir_p(path: str | Path) -> Result[str]:
    try:
        Path(path).mkdir(parents=True, exist_ok=True)
        return Ok(str(path))
    except OSError as exc:
        return _err("EIO", str(exc))


def size(path: str | Path) -> Result[int]:
    """Byte size of a file, or recursive total bytes of a directory."""
    p = Path(path)
    if not p.exists():
        return _err("ENOENT", f"path not found: {path}")
    try:
        if p.is_file():
            return Ok(p.stat().st_size)
        total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return Ok(total)
    except OSError as exc:
        return _err("EIO", str(exc))
