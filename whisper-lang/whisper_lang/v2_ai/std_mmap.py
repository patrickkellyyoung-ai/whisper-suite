"""Read-only, zero-copy file slices for the Whisper reference runtime."""
from __future__ import annotations

import errno
import mmap
import os
import stat
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.stdlib.fs import Err, FsError, Ok, Result

__all__ = ["mmap_slice"]


def _range(size: int, offset: int, length: int | None) -> tuple[int, int]:
    if type(offset) is not int or not 0 <= offset <= size:
        raise ValueError(f"offset must be an integer within 0..{size}")
    if length is None:
        return offset, size
    if type(length) is not int or not 0 <= length <= size - offset:
        raise ValueError(f"length must be an integer within 0..{size - offset}")
    return offset, offset + length


class MappedFileSlice:
    """Own a read-only mapping, or an empty range without an OS mapping.

    The caller must keep the file from being truncated while it is mapped.
    Release all borrowed memoryviews before closing this slice.
    """

    def __init__(self, path: str | os.PathLike[str], offset: int = 0, length: int | None = None):
        self._mapping = None
        self._closed = False
        self._delta = 0
        with open(path, "rb") as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("mmap needs a regular file")
            start, end = _range(info.st_size, offset, length)
            self._length = end - start
            if self._length:
                # Windows needs the allocation granularity rather than the page size.
                base = start - start % mmap.ALLOCATIONGRANULARITY
                self._delta = start - base
                self._mapping = mmap.mmap(file.fileno(), end - base, access=mmap.ACCESS_READ, offset=base)

    def __enter__(self) -> MappedFileSlice:
        if self._closed:
            raise ValueError("mapped slice is closed")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        return self._length

    def view(self, offset: int = 0, length: int | None = None) -> memoryview:
        if self._closed:
            raise ValueError("mapped slice is closed")
        start, end = _range(self._length, offset, length)
        if self._mapping is None:
            return memoryview(b"")
        with memoryview(self._mapping) as full:
            return full[self._delta + start:self._delta + end]

    def byte_at(self, offset: int) -> int:
        with self.view(offset, 1) as view:
            return view[0]

    def close(self) -> None:
        if self._mapping is not None:
            self._mapping.close()
        self._closed = True


def mmap_slice(path: str | os.PathLike[str], offset: int = 0,
               length: int | None = None) -> Result[MappedFileSlice]:
    """Open a range with the same Result convention as the filesystem stdlib."""
    try:
        return Ok(MappedFileSlice(path, offset, length))
    except (ValueError, TypeError) as exc:
        return Err(FsError("EINVAL", str(exc)))
    except OSError as exc:
        return Err(FsError(errno.errorcode.get(exc.errno, "EIO"), str(exc)))


def main() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[2] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_whisp2_016_std_mmap.py")
    if suite.countTestCases() == 0 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("WHISP2_016_OK: read-only mapped ranges and Whisper std.io verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
