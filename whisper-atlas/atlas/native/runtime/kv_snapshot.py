"""KV-cache snapshot to disk for instant session resume (ATLAS3-075).

A snapshot is one file:

    magic "ATLKVSNP" (8 bytes)
    header length (uint32 little-endian)
    header JSON: format version, session id, token count, layer layout,
                 per-tensor name/dtype/shape/byte offset/byte length, and the
                 SHA-256 of the payload
    payload: raw little-endian tensor bytes, back to back

``save_snapshot`` writes to a temporary file in the same folder, fsyncs, and
renames it over the target, so a crash mid-write never leaves a half-written
snapshot under the real name. ``load_snapshot`` verifies the magic, version,
header and payload digest before it returns anything. ``restore_into`` also
checks each tensor's shape and dtype against the cache it fills.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

MAGIC = b"ATLKVSNP"
FORMAT_VERSION = 1
_ALLOWED_DTYPES = {"float16", "float32"}


class SnapshotError(ValueError):
    """Raised for an invalid, corrupt or incompatible snapshot."""


@dataclass
class Snapshot:
    session_id: str
    token_count: int
    tensors: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


def _validate_tensors(tensors: Mapping[str, np.ndarray]) -> None:
    if not tensors:
        raise SnapshotError("a snapshot needs at least one tensor")
    for name, arr in tensors.items():
        if not name:
            raise SnapshotError("tensor names must be non-empty")
        if arr.dtype.name not in _ALLOWED_DTYPES:
            raise SnapshotError(f"tensor {name!r} has unsupported dtype {arr.dtype}")
        if arr.ndim == 0:
            raise SnapshotError(f"tensor {name!r} must have at least one dimension")


def save_snapshot(path: str | Path, snap: Snapshot) -> str:
    """Write ``snap`` atomically. Returns the payload SHA-256."""
    if not snap.session_id:
        raise SnapshotError("session_id is required")
    if snap.token_count < 0:
        raise SnapshotError("token_count must be non-negative")
    _validate_tensors(snap.tensors)

    entries = []
    chunks = []
    offset = 0
    for name, arr in snap.tensors.items():
        raw = np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        entries.append({
            "name": name,
            "dtype": arr.dtype.name,
            "shape": list(arr.shape),
            "offset": offset,
            "nbytes": len(raw),
        })
        chunks.append(raw)
        offset += len(raw)
    payload = b"".join(chunks)
    digest = hashlib.sha256(payload).hexdigest()
    header = {
        "format_version": FORMAT_VERSION,
        "session_id": snap.session_id,
        "token_count": int(snap.token_count),
        "tensors": entries,
        "payload_sha256": digest,
        "meta": snap.meta,
    }
    header_bytes = json.dumps(header, sort_keys=True).encode("utf-8")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(MAGIC)
            fh.write(struct.pack("<I", len(header_bytes)))
            fh.write(header_bytes)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return digest


def load_snapshot(path: str | Path) -> Snapshot:
    data = Path(path).read_bytes()
    if len(data) < len(MAGIC) + 4 or data[:len(MAGIC)] != MAGIC:
        raise SnapshotError("not a KV snapshot (bad magic)")
    (hlen,) = struct.unpack_from("<I", data, len(MAGIC))
    start = len(MAGIC) + 4
    if start + hlen > len(data):
        raise SnapshotError("truncated snapshot header")
    try:
        header = json.loads(data[start:start + hlen].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SnapshotError("corrupt snapshot header") from exc
    if header.get("format_version") != FORMAT_VERSION:
        raise SnapshotError(f"unsupported snapshot version {header.get('format_version')!r}")
    payload = data[start + hlen:]
    if hashlib.sha256(payload).hexdigest() != header.get("payload_sha256"):
        raise SnapshotError("payload digest mismatch: snapshot is corrupt")

    tensors: dict[str, np.ndarray] = {}
    total = 0
    for e in header["tensors"]:
        off, n = e["offset"], e["nbytes"]
        if off < 0 or off + n > len(payload):
            raise SnapshotError(f"tensor {e['name']!r} points outside the payload")
        dtype = np.dtype(e["dtype"]).newbyteorder("<")
        arr = np.frombuffer(payload, dtype=dtype, count=n // dtype.itemsize, offset=off)
        shape = tuple(e["shape"])
        if int(np.prod(shape)) * dtype.itemsize != n:
            raise SnapshotError(f"tensor {e['name']!r} shape does not match its byte length")
        tensors[e["name"]] = arr.reshape(shape).copy()
        total += n
    if total != len(payload):
        raise SnapshotError("payload has bytes not described by the header")
    return Snapshot(session_id=header["session_id"], token_count=header["token_count"],
                    tensors=tensors, meta=header.get("meta", {}))


def restore_into(snap: Snapshot, cache: Mapping[str, np.ndarray]) -> int:
    """Copy snapshot tensors into existing cache buffers. Returns tokens restored."""
    for name, src in snap.tensors.items():
        if name not in cache:
            raise SnapshotError(f"cache has no buffer for {name!r}")
        dst = cache[name]
        if tuple(dst.shape) != tuple(src.shape):
            raise SnapshotError(f"shape mismatch for {name!r}: {src.shape} vs {dst.shape}")
        if dst.dtype != src.dtype:
            raise SnapshotError(f"dtype mismatch for {name!r}: {src.dtype} vs {dst.dtype}")
        np.copyto(dst, src)
    return snap.token_count
