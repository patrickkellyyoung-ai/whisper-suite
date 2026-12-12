"""Authorized file reading tool (APEX-026).

Every read goes through a workspace boundary: the resolved path must live
inside the authorized root, so ``..`` traversal, absolute escapes, and
symlinks that point outside the workspace are refused before any byte is
opened. Reads respect a byte cap and detect the encoding of text files
(UTF-8, UTF-8 BOM, UTF-16, latin-1) while reporting binary files as binary
instead of mangling them into a lossy string.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from apex.contracts import ApexError

DEFAULT_MAX_BYTES = 1_000_000
SNIFF_BYTES = 8192

# Control bytes that are normal inside text files; anything else below 0x20
# (other than tab/newline/carriage return/form feed) hints at binary content.
_TEXT_CONTROLS = {9, 10, 11, 12, 13, 27}


class ReadError(ApexError):
    """Raised when a read is refused or cannot be satisfied."""

    def __init__(self, code: str, message: str, *, cause: str | None = None) -> None:
        super().__init__(code, message, recoverable=False, cause=cause)
        self.code = code


@dataclass
class ReadResult:
    """Outcome of a permitted read."""

    path: str
    size: int
    encoding: str | None
    is_binary: bool
    text: str | None = None
    data: bytes = b""
    truncated: bool = False
    sha256: str = ""
    metadata: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "size": self.size,
            "encoding": self.encoding,
            "is_binary": self.is_binary,
            "truncated": self.truncated,
            "sha256": self.sha256,
            "text": self.text,
            "metadata": dict(self.metadata),
        }


def workspace_root(root: str | os.PathLike[str]) -> Path:
    """Return the canonical workspace root, which must already exist."""
    path = Path(root).expanduser()
    if not path.exists():
        raise ReadError("NO_WORKSPACE", f"workspace does not exist: {path}")
    if not path.is_dir():
        raise ReadError("BAD_WORKSPACE", f"workspace is not a directory: {path}")
    return path.resolve(strict=True)


def resolve_in_workspace(root: str | os.PathLike[str], target: str | os.PathLike[str]) -> Path:
    """Resolve ``target`` and prove it is inside ``root``.

    Symlinks are followed before the containment check, so a link that points
    outside the workspace is rejected even though the link itself lives inside.
    """
    base = workspace_root(root)
    raw = Path(target).expanduser()
    candidate = raw if raw.is_absolute() else base / raw
    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError) as exc:  # pragma: no cover - platform edge
        raise ReadError("BAD_PATH", f"cannot resolve path: {target}", cause=str(exc)) from exc
    base_str = str(base)
    resolved_str = str(resolved)
    inside = resolved_str == base_str or resolved_str.startswith(base_str + os.sep)
    if not inside:
        raise ReadError(
            "OUTSIDE_WORKSPACE",
            f"path escapes the authorized workspace: {target}",
        )
    return resolved


def detect_encoding(data: bytes) -> tuple[str, str]:
    """Return ``(encoding, text)`` for a text payload.

    Order matters: BOM sniffing wins, then strict UTF-8, then latin-1 which can
    decode any byte sequence, so detection is total and never raises.
    """
    if data.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig", data.decode("utf-8-sig")
    if data.startswith(b"\xff\xfe"):
        return "utf-16-le", data.decode("utf-16-le", errors="replace").lstrip("\ufeff")
    if data.startswith(b"\xfe\xff"):
        return "utf-16-be", data.decode("utf-16-be", errors="replace").lstrip("\ufeff")
    try:
        return "utf-8", data.decode("utf-8")
    except UnicodeDecodeError:
        return "latin-1", data.decode("latin-1")


def looks_binary(data: bytes) -> bool:
    """Binary when the sample has a NUL byte or is full of exotic controls.

    UTF-16/UTF-32 payloads are full of NUL bytes yet are perfectly readable,
    so a BOM with the matching byte pattern wins over the NUL heuristic.
    """
    if not data:
        return False
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        return False
    if data.startswith(b"\x00\x00\xfe\xff") or data.startswith(b"\xff\xfe\x00\x00"):
        return False
    if b"\x00" in data[:SNIFF_BYTES]:
        return True
    sample = data[:SNIFF_BYTES]
    suspicious = sum(
        1 for byte in sample if byte < 0x20 and byte not in _TEXT_CONTROLS
    )
    return suspicious / len(sample) > 0.10


def read_file(
    root: str | os.PathLike[str],
    target: str | os.PathLike[str],
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    allow_truncate: bool = False,
    force_binary: bool = False,
) -> ReadResult:
    """Read a file inside the workspace.

    Raises :class:`ReadError` for escapes, missing paths, directories, and
    oversize files (unless ``allow_truncate`` asks for a capped head read).
    """
    if max_bytes <= 0:
        raise ReadError("BAD_LIMIT", "max_bytes must be positive")
    path = resolve_in_workspace(root, target)
    if not path.exists():
        raise ReadError("NOT_FOUND", f"file does not exist: {target}")
    if path.is_dir():
        raise ReadError("IS_DIRECTORY", f"path is a directory: {target}")
    if not path.is_file():
        raise ReadError("NOT_A_FILE", f"path is not a regular file: {target}")

    size = path.stat().st_size
    truncated = False
    if size > max_bytes:
        if not allow_truncate:
            raise ReadError(
                "TOO_LARGE",
                f"file is {size} bytes which exceeds the {max_bytes} byte cap",
            )
        truncated = True

    with path.open("rb") as handle:
        data = handle.read(max_bytes)

    binary = force_binary or looks_binary(data)
    result = ReadResult(
        path=str(path),
        size=len(data),
        encoding=None if binary else detect_encoding(data)[0],
        is_binary=binary,
        text=None,
        data=b"",
        truncated=truncated,
        sha256=hashlib.sha256(data).hexdigest(),
        metadata={"max_bytes": max_bytes, "total_bytes": size},
    )
    if binary:
        result.data = data
    else:
        _encoding, text = detect_encoding(data)
        result.text = text
    return result


def read_text(
    root: str | os.PathLike[str],
    target: str | os.PathLike[str],
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    allow_truncate: bool = False,
) -> str:
    """Convenience wrapper that refuses binary files outright."""
    result = read_file(root, target, max_bytes=max_bytes, allow_truncate=allow_truncate)
    if result.is_binary:
        raise ReadError("BINARY_FILE", f"file is binary: {target}")
    return result.text or ""


def _self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "workspace"
        (root / "pkg").mkdir(parents=True)
        (root / "pkg" / "hello.txt").write_bytes("héllo wörld\n".encode("utf-8"))
        (root / "latin.txt").write_bytes("caf\xe9\n".encode("latin-1"))
        (root / "bom.txt").write_bytes(b"\xef\xbb\xbfwith bom\n")
        (root / "blob.bin").write_bytes(b"\x00\x01\x02\x03binary\x00tail")
        (root / "big.txt").write_bytes(b"x" * 500)
        outside = Path(tmp) / "secret.txt"
        outside.write_bytes(b"do not read me")

        ok = read_file(root, "pkg/hello.txt")
        assert ok.encoding == "utf-8" and ok.text == "héllo wörld\n"
        assert ok.is_binary is False and ok.size == len("héllo wörld\n".encode())
        assert ok.sha256 == hashlib.sha256("héllo wörld\n".encode()).hexdigest()

        assert read_file(root, "latin.txt").encoding == "latin-1"
        assert read_file(root, "bom.txt").encoding == "utf-8-sig"

        blob = read_file(root, "blob.bin")
        assert blob.is_binary is True and blob.text is None and blob.data

        for escape in ("../secret.txt", str(outside), "pkg/../../secret.txt"):
            try:
                read_file(root, escape)
                raise AssertionError(f"{escape} should be refused")
            except ReadError as exc:
                assert exc.code == "OUTSIDE_WORKSPACE", exc.code

        try:
            read_file(root, "big.txt", max_bytes=100)
            raise AssertionError("oversize read should be refused")
        except ReadError as exc:
            assert exc.code == "TOO_LARGE"

        head = read_file(root, "big.txt", max_bytes=100, allow_truncate=True)
        assert head.truncated is True and len(head.text or "") == 100

        try:
            read_file(root, "missing.txt")
            raise AssertionError("missing file should be refused")
        except ReadError as exc:
            assert exc.code == "NOT_FOUND"

        try:
            read_file(root, "pkg")
            raise AssertionError("directory should be refused")
        except ReadError as exc:
            assert exc.code == "IS_DIRECTORY"

        link = root / "escape_link"
        try:
            os.symlink(outside, link)
        except (OSError, NotImplementedError):  # pragma: no cover - needs privileges
            link = None
        if link is not None:
            try:
                read_file(root, "escape_link")
                raise AssertionError("symlink escape should be refused")
            except ReadError as exc:
                assert exc.code == "OUTSIDE_WORKSPACE"

    print("APEX_026_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        _self_test()
        return 0
    if len(args) < 2:
        raise SystemExit("usage: fs_read.py <workspace> <path>")
    result = read_file(args[0], args[1])
    if result.is_binary:
        print(f"binary {result.size} bytes sha256={result.sha256}")
    else:
        print(result.text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
