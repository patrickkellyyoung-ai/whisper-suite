"""Result-based Filesystem & Path API for Whisper stdlib."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Generic, List, TypeVar, Union

T = TypeVar("T")
E = TypeVar("E")


@dataclass(frozen=True)
class FsError:
    code: str
    message: str


@dataclass(frozen=True)
class Ok(Generic[T]):
    value: T

    def is_ok(self) -> bool:
        return True

    def is_err(self) -> bool:
        return False

    def unwrap(self) -> T:
        return self.value


@dataclass(frozen=True)
class Err(Generic[E]):
    error: E

    def is_ok(self) -> bool:
        return False

    def is_err(self) -> bool:
        return True

    def unwrap(self) -> None:
        raise RuntimeError(f"Called unwrap() on Err: {self.error}")


Result = Union[Ok[T], Err[FsError]]


def read_text(path: str, encoding: str = "utf-8") -> Result[str]:
    try:
        with open(path, "r", encoding=encoding) as f:
            return Ok(f.read())
    except OSError as exc:
        return Err(FsError("ENOENT" if isinstance(exc, FileNotFoundError) else "EIO", str(exc)))


def write_text(path: str, content: str, encoding: str = "utf-8") -> Result[int]:
    try:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding=encoding) as f:
            written = f.write(content)
        return Ok(written)
    except OSError as exc:
        return Err(FsError("EIO", str(exc)))


def read_bytes(path: str) -> Result[bytes]:
    try:
        with open(path, "rb") as f:
            return Ok(f.read())
    except OSError as exc:
        return Err(FsError("ENOENT" if isinstance(exc, FileNotFoundError) else "EIO", str(exc)))


def list_dir(path: str) -> Result[List[str]]:
    try:
        return Ok(sorted(os.listdir(path)))
    except OSError as exc:
        return Err(FsError("ENOENT" if isinstance(exc, FileNotFoundError) else "EIO", str(exc)))


def mkdir(path: str, exist_ok: bool = True) -> Result[str]:
    try:
        os.makedirs(path, exist_ok=exist_ok)
        return Ok(path)
    except OSError as exc:
        return Err(FsError("EIO", str(exc)))


def exists(path: str) -> bool:
    return os.path.exists(path)


def path_join(*parts: str) -> str:
    return os.path.join(*parts)
