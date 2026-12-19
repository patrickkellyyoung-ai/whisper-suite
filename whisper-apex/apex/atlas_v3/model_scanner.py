"""One-click GGUF folder scanner with auto-register for ATLAS (APEX2-073).

``scan_folder`` walks a directory tree, reads only the fixed GGUF header of
each ``.gguf`` file (magic, version, tensor count, metadata count), and returns
``ModelRecord`` objects. Files that are not valid GGUF are reported as
rejected with a reason; they are never registered.

``register_all`` adds the valid records to a registry (anything with
``add(record)`` and ``__contains__``), skipping paths already present, so
re-running the scan is idempotent.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
HEADER_BYTES = 24  # magic(4) + version(4) + tensor_count(8) + kv_count(8)


@dataclass(frozen=True)
class ModelRecord:
    path: str
    name: str
    size_bytes: int
    mtime: float
    gguf_version: int
    tensor_count: int
    metadata_count: int


@dataclass(frozen=True)
class Rejection:
    path: str
    reason: str


@dataclass(frozen=True)
class ScanReport:
    accepted: tuple[ModelRecord, ...]
    rejected: tuple[Rejection, ...]


class Registry(Protocol):
    def add(self, record: ModelRecord) -> None: ...
    def __contains__(self, path: object) -> bool: ...


def read_gguf_header(path: str) -> tuple[int, int, int]:
    """Return (version, tensor_count, metadata_count) or raise ValueError."""
    with open(path, "rb") as fh:
        head = fh.read(HEADER_BYTES)
    if len(head) < HEADER_BYTES:
        raise ValueError("file is shorter than a GGUF header")
    if head[:4] != GGUF_MAGIC:
        raise ValueError("missing GGUF magic")
    version, tensor_count, kv_count = struct.unpack("<IQQ", head[4:])
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported GGUF version {version}")
    if tensor_count == 0:
        raise ValueError("GGUF file declares zero tensors")
    return version, tensor_count, kv_count


def scan_folder(root: str, recursive: bool = True) -> ScanReport:
    """Scan ``root`` for GGUF files. Symlinked directories are not followed."""
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"{root!r} is not a folder")
    candidates = base.rglob("*.gguf") if recursive else base.glob("*.gguf")
    accepted: list[ModelRecord] = []
    rejected: list[Rejection] = []
    for path in sorted(candidates):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            version, tensors, kv = read_gguf_header(str(path))
        except (OSError, ValueError) as exc:
            rejected.append(Rejection(str(path), str(exc)))
            continue
        stat = path.stat()
        accepted.append(ModelRecord(
            path=str(path.resolve()),
            name=path.stem,
            size_bytes=stat.st_size,
            mtime=stat.st_mtime,
            gguf_version=version,
            tensor_count=tensors,
            metadata_count=kv,
        ))
    return ScanReport(tuple(accepted), tuple(rejected))


def register_all(report: ScanReport, registry: Registry) -> list[ModelRecord]:
    """Add accepted records not yet in ``registry``. Returns the newly added ones."""
    added = []
    for record in report.accepted:
        if record.path in registry:
            continue
        registry.add(record)
        added.append(record)
    return added


def scan_and_register(root: str, registry: Registry, recursive: bool = True) -> dict[str, int]:
    """One click: scan a folder and register what it finds. Returns counts."""
    report = scan_folder(root, recursive=recursive)
    added = register_all(report, registry)
    return {
        "found": len(report.accepted),
        "rejected": len(report.rejected),
        "registered": len(added),
        "skipped_existing": len(report.accepted) - len(added),
    }
