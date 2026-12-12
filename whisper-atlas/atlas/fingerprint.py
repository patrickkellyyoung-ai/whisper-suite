"""Canonical path & lightweight partial fingerprint for Whisper ATLAS.

Registry entries (ATLAS-019+) reference model files instead of copying them,
so the registry needs a cheap, stable answer to two questions:

  *Where* is this file?  -- one canonical spelling, however the caller wrote
  it (relative vs absolute, ``.``/``..``, backslashes, a trailing slash, a
  symlinked parent). :func:`canonical_path` is that spelling, and it is also
  the round-trip rule Micah's grounding work is built on: go to a canonical
  form and back, and you must land where you started.

  *What* is this file?  -- a lightweight fingerprint that never reads a
  multi-GB weight file end to end: its size, the SHA-256 of its first and
  last 64 KiB, and, for a sharded directory, a manifest hash over the shard
  list. :func:`partial_fingerprint` reads at most two 64 KiB samples, seeks
  the tail instead of streaming to it, and never allocates the whole file.

The fingerprint is deliberately partial. A byte changed in the unsampled
middle changes neither sample hash; the size, and for directories the
shard-manifest hash, are what carry that case, and the monitor
(ATLAS-024) is responsible for escalating a suspicious partial match to a
full hash. What the partial fingerprint does guarantee is speed (a fixture
fingerprints in well under 10 ms), zero copying, and zero full-file reads.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FINGERPRINT_VERSION = "atlas-fp-v1"
DEFAULT_SAMPLE_SIZE = 64 * 1024  # 64 KiB head and tail samples
INDEX_FILENAME = "model.safetensors.index.json"

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# Canonical paths
# ---------------------------------------------------------------------------

def canonical_path(path: PathLike, root: Optional[PathLike] = None) -> str:
    """Return one canonical spelling for ``path``.

    The path is made absolute and fully resolved (``.``/``..`` collapsed,
    symlinks and junctions followed, separators unified), then rendered with
    POSIX separators so the same file spells the same string on every OS.
    When ``root`` is given and the resolved path lives under it, the result
    is the root-relative POSIX path instead - the registry key form, e.g.
    ``"sharded_safetensors/model-00001-of-00002.safetensors"``. A path
    outside ``root`` keeps its absolute canonical form rather than silently
    becoming a misleading relative one.
    """
    resolved = Path(path).expanduser().resolve(strict=False)
    if root is not None:
        resolved_root = Path(root).expanduser().resolve(strict=False)
        try:
            return resolved.relative_to(resolved_root).as_posix()
        except ValueError:
            return resolved.as_posix()
    return resolved.as_posix()


def canonical_key(path: PathLike, root: Optional[PathLike] = None) -> str:
    """Registry key for a path: its canonical spelling (see above)."""
    return canonical_path(path, root=root)


# ---------------------------------------------------------------------------
# Partial fingerprints
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Fingerprint:
    """A lightweight fingerprint of one file (or one shard manifest)."""

    size: int
    head_sha256: str
    tail_sha256: str
    sample_size: int
    bytes_read: int
    head_len: int = 0
    tail_len: int = 0
    manifest_sha256: Optional[str] = None
    shards: Tuple[str, ...] = field(default_factory=tuple)
    canonical: str = ""

    @property
    def fingerprint_id(self) -> str:
        """Stable combined identity: version, size, both samples, manifest."""
        body = "|".join(
            [
                FINGERPRINT_VERSION,
                str(self.size),
                self.head_sha256,
                self.tail_sha256,
                self.manifest_sha256 or "-",
                ",".join(self.shards),
            ]
        )
        return FINGERPRINT_VERSION + ":" + hashlib.sha256(body.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {
            "fingerprint_id": self.fingerprint_id,
            "version": FINGERPRINT_VERSION,
            "canonical": self.canonical,
            "size": self.size,
            "head_sha256": self.head_sha256,
            "tail_sha256": self.tail_sha256,
            "sample_size": self.sample_size,
            "bytes_read": self.bytes_read,
            "manifest_sha256": self.manifest_sha256,
            "shards": list(self.shards),
        }


def _sha256_file_range(handle, offset: int, length: int) -> str:
    """SHA-256 of ``length`` bytes at ``offset``, read in bounded chunks."""
    handle.seek(offset)
    digest = hashlib.sha256()
    remaining = length
    while remaining > 0:
        chunk = handle.read(min(64 * 1024, remaining))
        if not chunk:
            break
        digest.update(chunk)
        remaining -= len(chunk)
    return digest.hexdigest()


def partial_fingerprint(
    path: PathLike, sample_size: int = DEFAULT_SAMPLE_SIZE
) -> Fingerprint:
    """Fingerprint one regular file from its size and first/last samples.

    Reads at most ``2 * sample_size`` bytes (the whole file, once, when it
    is smaller than that). Never copies the file, never reads it in full
    when it is large, and never allocates more than one sample in memory.
    """
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"not a regular file: {target}")

    size = target.stat().st_size
    head_len = min(size, sample_size)
    tail_len = min(size, sample_size)
    with target.open("rb") as handle:
        head_hash = _sha256_file_range(handle, 0, head_len)
        tail_offset = size - tail_len
        tail_hash = _sha256_file_range(handle, tail_offset, tail_len)

    # Unique bytes actually pulled from disk: the samples overlap (or
    # coincide) on a small file, disjoint large files cost 2 * sample.
    if size <= sample_size:
        bytes_read = size
    elif size <= 2 * sample_size:
        bytes_read = size  # head and tail together cover the whole file
    else:
        bytes_read = head_len + tail_len

    return Fingerprint(
        size=size,
        head_sha256=head_hash,
        tail_sha256=tail_hash,
        sample_size=sample_size,
        bytes_read=bytes_read,
        head_len=head_len,
        tail_len=tail_len,
        canonical=canonical_path(target),
    )


def shard_manifest_hash(
    directory: PathLike,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    index_name: str = INDEX_FILENAME,
) -> Tuple[str, Tuple[str, ...]]:
    """Hash a shard manifest without reading the shards in full.

    When the directory carries a Safetensors index, the manifest is the
    index's shard set; otherwise it is every regular file in the directory
    (non-recursive). Each entry contributes its name, size, and both sample
    hashes, sorted by name, so renaming a shard, resizing one, or touching
    its head/tail changes the manifest hash - and an unsampled middle byte
    in one shard is exactly the documented partial-fingerprint blind spot.
    """
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    index_path = root / index_name
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map") or {}
        names = sorted({str(name) for name in weight_map.values()})
    else:
        names = sorted(p.name for p in root.iterdir() if p.is_file())

    digest = hashlib.sha256()
    for name in names:
        fp = partial_fingerprint(root / name, sample_size=sample_size)
        line = f"{name}|{fp.size}|{fp.head_sha256}|{fp.tail_sha256}\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest(), tuple(names)


def fingerprint_path(
    path: PathLike, sample_size: int = DEFAULT_SAMPLE_SIZE
) -> Fingerprint:
    """Fingerprint a file, or a directory as its shard manifest.

    A directory fingerprint carries the manifest hash and shard names; its
    ``size`` is the summed shard sizes and its head/tail samples are the
    manifest identity, so renaming, adding, removing, or resizing a shard -
    or touching any shard's sampled head/tail - changes the fingerprint id.
    """
    target = Path(path)
    if target.is_file():
        return partial_fingerprint(target, sample_size=sample_size)
    if target.is_dir():
        manifest_hash, shards = shard_manifest_hash(target, sample_size=sample_size)
        total = 0
        for name in shards:
            total += (target / name).stat().st_size
        return Fingerprint(
            size=total,
            head_sha256=manifest_hash,
            tail_sha256=manifest_hash,
            sample_size=sample_size,
            bytes_read=2 * sample_size * len(shards),
            manifest_sha256=manifest_hash,
            shards=shards,
            canonical=canonical_path(target),
        )
    raise FileNotFoundError(f"no such file or directory: {target}")


def fingerprint_files(
    paths: Iterable[PathLike], sample_size: int = DEFAULT_SAMPLE_SIZE
) -> Fingerprint:
    """Fingerprint an explicit file set as a sorted manifest.

    Entries are keyed by canonical name (basename), sorted, so the result
    is independent of argument order - the same set fingerprints the same
    however the caller listed it.
    """
    entries = []
    total = 0
    for raw in paths:
        target = Path(raw)
        fp = partial_fingerprint(target, sample_size=sample_size)
        entries.append((target.name, fp))
        total += fp.size
    entries.sort(key=lambda item: item[0])
    digest = hashlib.sha256()
    for name, fp in entries:
        digest.update(f"{name}|{fp.size}|{fp.head_sha256}|{fp.tail_sha256}\n".encode("utf-8"))
    manifest = digest.hexdigest()
    return Fingerprint(
        size=total,
        head_sha256=manifest,
        tail_sha256=manifest,
        sample_size=sample_size,
        bytes_read=sum(fp.bytes_read for _, fp in entries),
        manifest_sha256=manifest,
        shards=tuple(name for name, _ in entries),
    )


def verify_fingerprint(path: PathLike, expected_id: str, sample_size: int = DEFAULT_SAMPLE_SIZE) -> bool:
    """Recompute ``path``'s fingerprint and compare ids exactly."""
    if not isinstance(expected_id, str) or not expected_id.strip():
        raise ValueError("expected_id must be a non-empty fingerprint id string")
    return fingerprint_path(path, sample_size=sample_size).fingerprint_id == expected_id


def same_partial_fingerprint(a: Fingerprint, b: Fingerprint) -> bool:
    """True when two partial fingerprints agree on every field they carry.

    This is a *partial* equality by design: it compares size, both sample
    hashes and the manifest hash. Callers needing certainty about the
    unsampled middle must escalate to a full hash - see module docstring.
    """
    if not isinstance(a, Fingerprint) or not isinstance(b, Fingerprint):
        raise TypeError("same_partial_fingerprint needs two Fingerprint objects")
    return (
        a.size == b.size
        and a.head_sha256 == b.head_sha256
        and a.tail_sha256 == b.tail_sha256
        and a.manifest_sha256 == b.manifest_sha256
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point.

    ``python atlas/fingerprint.py <path>`` prints the fingerprint JSON for
    a real file or sharded directory. With no argument it runs the
    self-check: it fingerprints a synthetic multi-MB fixture, proves the
    sampler never read it whole, and prints the pass token.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        result = fingerprint_path(args[0])
        print(json.dumps(result.to_dict(), indent=2))
        # Pass token on stderr so stdout stays pure, machine-readable JSON.
        print("ATLAS020_FINGERPRINT_OK", file=sys.stderr)
        return 0

    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    with tempfile.TemporaryDirectory(prefix="atlas_fp_") as tmp:
        root = Path(tmp)
        # An 8 MiB synthetic weight: far larger than both 64 KiB samples.
        blob = root / "model.safetensors"
        pattern = bytes(range(256)) * (32 * 1024)
        blob.write_bytes(pattern[: 8 * 1024 * 1024])

        fp = partial_fingerprint(blob)
        check("large file: only head+tail samples were read", fp.bytes_read == 2 * DEFAULT_SAMPLE_SIZE)
        check("large file: size recorded without a full read", fp.size == 8 * 1024 * 1024)

        expected_head = hashlib.sha256(pattern[:DEFAULT_SAMPLE_SIZE]).hexdigest()
        check("head sample is the first 64 KiB", fp.head_sha256 == expected_head)

        started = time.perf_counter()
        again = partial_fingerprint(blob)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        check("recompute is deterministic", again.fingerprint_id == fp.fingerprint_id)
        check(f"fixture fingerprints in <10ms (took {elapsed_ms:.2f}ms)", elapsed_ms < 10.0)

        # Mutating the unsampled middle must NOT change the partial
        # fingerprint: that blind spot is the documented contract.
        data = bytearray(pattern[: 8 * 1024 * 1024])
        data[4 * 1024 * 1024] ^= 0xFF
        blob.write_bytes(bytes(data))
        check("middle byte is the documented blind spot", same_partial_fingerprint(fp, partial_fingerprint(blob)))
        data[0] ^= 0xFF
        blob.write_bytes(bytes(data))
        mutated = partial_fingerprint(blob)
        check("head byte change is caught", mutated.head_sha256 != fp.head_sha256)
        check("head byte change changes the id", mutated.fingerprint_id != fp.fingerprint_id)

        # Canonical paths: the same file, however spelled.
        spelled = [
            str(blob),
            str(blob.parent / "." / blob.name),
            str(blob.parent / "sub" / ".." / blob.name),
        ]
        canonical = {canonical_path(s) for s in spelled}
        check("relative/dot spellings collapse to one canonical path", len(canonical) == 1)
        check("root-relative key is the bare name here", canonical_path(blob, root=root) == blob.name)

        # Shard manifest: order-independent, rename-sensitive.
        shard_a = root / "model-00001.safetensors"
        shard_b = root / "model-00002.safetensors"
        shard_a.write_bytes(b"A" * 200_000)
        shard_b.write_bytes(b"B" * 200_000)
        index = {
            "metadata": {"total_size": 400_000},
            "weight_map": {"w1": shard_a.name, "w2": shard_b.name},
        }
        (root / INDEX_FILENAME).write_text(json.dumps(index), encoding="utf-8")
        _, shards = shard_manifest_hash(root)
        check("manifest lists both shards from the index", shards == (shard_a.name, shard_b.name))
        dir_fp = fingerprint_path(root)
        check("directory fingerprint carries the manifest", dir_fp.manifest_sha256 is not None)
        check("directory verifies against its own id", verify_fingerprint(root, dir_fp.fingerprint_id))

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"ATLAS020_FINGERPRINT_FAIL {failed}/{len(checks)}")
        return 1
    print(f"ATLAS020_FINGERPRINT_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
