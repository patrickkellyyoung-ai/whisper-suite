"""Atomic file creation inside an explicitly authorized workspace."""
from __future__ import annotations

import hashlib
import os
import stat
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.contracts import ApexError
from apex.tools.fs_read import ReadError, resolve_in_workspace


class WriteError(ApexError):
    def __init__(self, code: str, message: str, *, cause: str | None = None):
        super().__init__(code, message, cause=cause)


@dataclass(frozen=True)
class WriteResult:
    path: str
    size: int
    sha256: str
    overwritten: bool


def _target(root: str | Path, target: str | Path) -> Path:
    raw = Path(target)
    # NTFS streams and device names are not ordinary workspace files.
    for part in raw.parts[1:] if raw.anchor else raw.parts:
        if part in (".", ".."):
            continue
        stem = part.split(".", 1)[0].upper()
        if (":" in part or part.endswith((" ", "."))
                or stem in {"CON", "PRN", "AUX", "NUL"}
                or stem in {f"{prefix}{n}" for prefix in ("COM", "LPT") for n in range(1, 10)}):
            raise WriteError("BAD_PATH", f"not an ordinary file path: {target}")
    try:
        path = resolve_in_workspace(root, raw)
        base = Path(root).expanduser().resolve(strict=True)
    except ReadError as exc:
        raise WriteError(exc.code, exc.message, cause=exc.cause) from exc
    if path == base:
        raise WriteError("IS_DIRECTORY", "cannot write the workspace root")
    return path


def write_file(
    root: str | Path,
    target: str | Path,
    content: str | bytes,
    *,
    overwrite: bool = False,
    create_parents: bool = True,
    encoding: str = "utf-8",
) -> WriteResult:
    """Publish complete bytes atomically; existing files require explicit opt-in.

    No-overwrite publication uses a hard link, so a competing creator cannot
    be silently replaced between an existence check and publication.
    Workspace directory topology must not be concurrently changed by outsiders.
    """
    if not isinstance(content, (str, bytes)):
        raise WriteError("BAD_CONTENT", "content must be text or bytes")
    data = content.encode(encoding) if isinstance(content, str) else content
    path = _target(root, target)
    temporary: Path | None = None
    try:
        existed = path.exists()
        if existed and not path.is_file():
            raise WriteError("NOT_A_FILE", f"not a regular file: {path}")
        if existed and not overwrite:
            raise WriteError("ALREADY_EXISTS", f"overwrite not authorized: {path}")
        mode = stat.S_IMODE(path.stat().st_mode) if existed else None
        if create_parents:
            path.parent.mkdir(parents=True, exist_ok=True)
        if _target(root, target) != path:
            raise WriteError("PATH_CHANGED", "workspace path changed during creation")
        fd, name = tempfile.mkstemp(prefix=".apex-write-", dir=path.parent)
        temporary = Path(name)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            temporary.chmod(mode)
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
        return WriteResult(str(path), len(data), hashlib.sha256(data).hexdigest(), existed)
    except FileExistsError as exc:
        raise WriteError("ALREADY_EXISTS", f"overwrite not authorized: {path}", cause=str(exc)) from exc
    except OSError as exc:
        raise WriteError("WRITE_FAILED", f"cannot publish file: {path}", cause=str(exc)) from exc
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main() -> int:
    import pytest

    rc = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "test_apex_027_fs_write.py"), "-q"])
    if rc == 0:
        print("APEX027_FS_WRITE_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
