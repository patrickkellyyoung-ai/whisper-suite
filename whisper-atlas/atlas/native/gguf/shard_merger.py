"""GGUF split-shard discovery and merge plan (ATLAS3-012).

llama.cpp-style split models are stored as ``base-00001-of-00003.gguf``,
``base-00002-of-00003.gguf`` and so on. ``plan_merge`` takes the paths of one
model's shards and:

1. parses each file name into (base, index, total), rejecting mixed bases,
   mixed totals, duplicates, out-of-range indices, and missing shards;
2. reads the fixed GGUF header of every shard (magic, version, tensor count)
   and checks all shards agree on the GGUF version;
3. returns a ``MergePlan``: the ordered shard list, per-shard tensor counts and
   the combined tensor count.

``MergePlan.open_order`` is the order a loader must read tensors in. The
plan does not rewrite any file. Merging the bytes into one file is a separate
step and is not performed here.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
_SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$")


class ShardError(ValueError):
    """Raised when a shard set is incomplete, inconsistent or unreadable."""


@dataclass(frozen=True)
class ShardName:
    path: Path
    base: str
    index: int
    total: int


@dataclass(frozen=True)
class ShardInfo:
    name: ShardName
    version: int
    tensor_count: int


@dataclass(frozen=True)
class MergePlan:
    base: str
    total: int
    shards: tuple[ShardInfo, ...]

    @property
    def open_order(self) -> tuple[Path, ...]:
        return tuple(s.name.path for s in self.shards)

    @property
    def total_tensors(self) -> int:
        return sum(s.tensor_count for s in self.shards)


def parse_shard_name(path: str | Path) -> ShardName:
    p = Path(path)
    m = _SHARD_RE.match(p.name)
    if not m:
        raise ShardError(f"{p.name!r} is not a split shard name")
    index = int(m.group("index"))
    total = int(m.group("total"))
    if total < 1:
        raise ShardError("shard total must be at least 1")
    if not 1 <= index <= total:
        raise ShardError(f"shard index {index} outside 1..{total}")
    return ShardName(p, m.group("base"), index, total)


def read_header(path: Path) -> tuple[int, int]:
    """Return (version, tensor_count) from a GGUF header, or raise ShardError."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(24)
    except OSError as exc:
        raise ShardError(f"cannot read {path.name}: {exc}") from exc
    if len(head) < 24 or head[:4] != GGUF_MAGIC:
        raise ShardError(f"{path.name} is not a GGUF file")
    version, tensors, _kv = struct.unpack("<IQQ", head[4:])
    if version not in SUPPORTED_VERSIONS:
        raise ShardError(f"{path.name} has unsupported GGUF version {version}")
    return version, tensors


def plan_merge(paths: Sequence[str | Path]) -> MergePlan:
    if not paths:
        raise ShardError("no shard paths given")
    names = [parse_shard_name(p) for p in paths]
    bases = {n.base for n in names}
    totals = {n.total for n in names}
    if len(bases) != 1:
        raise ShardError(f"shards belong to different models: {sorted(bases)}")
    if len(totals) != 1:
        raise ShardError(f"shards disagree on the total count: {sorted(totals)}")
    total = totals.pop()
    indices = [n.index for n in names]
    if len(set(indices)) != len(indices):
        raise ShardError("duplicate shard index")
    missing = sorted(set(range(1, total + 1)) - set(indices))
    if missing:
        raise ShardError(f"missing shards: {missing}")
    if len(indices) != total:
        raise ShardError(f"expected {total} shards, got {len(indices)}")

    ordered = sorted(names, key=lambda n: n.index)
    infos = []
    versions = set()
    for n in ordered:
        version, tensors = read_header(n.path)
        versions.add(version)
        infos.append(ShardInfo(n, version, tensors))
    if len(versions) != 1:
        raise ShardError(f"shards mix GGUF versions: {sorted(versions)}")
    return MergePlan(base=bases.pop(), total=total, shards=tuple(infos))


def shard_filename(base: str, index: int, total: int) -> str:
    return f"{base}-{index:05d}-of-{total:05d}.gguf"
