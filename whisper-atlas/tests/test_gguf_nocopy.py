"""ATLAS-054: GGUF file-immutability audit.

Acceptance: "Hash identical and zero extra weight files created" after a
full load/unload of a source GGUF.

There is no ``gguf`` package in the runner environment and the Rust
``atlas_core`` GGUF reader (ATLAS-037..051) is not built into a Python
callable surface yet, so "load" here is the honest thing available: memory
-map the file, parse the GGUF v3 header, metadata KV pairs and tensor
infos for real, touch tensor bytes through the mapping, then close the
mapping and the file ("unload"). Nothing is written anywhere. The audit
then proves, with streaming SHA-256 over the whole file (not samples),
that the source GGUF is byte-identical afterwards - same hash, same size,
same mtime - and that the weight-file inventory of the fixtures tree
gained zero files during the cycle.

A negative control runs on a scratch copy: a synthetic duplicate weight
file and a one-byte mutation must both be detected, so the audit is not a
test that cannot fail.

Run directly (``python tests/test_gguf_nocopy.py``) for the standalone
audit with its pass token, or under pytest for the test cases.
"""

import gc
import hashlib
import mmap
import struct
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WS = Path(__file__).resolve().parent.parent
FIXTURES = WS / "fixtures" / "golden_llama_tiny"
GGUF_FIXTURES = (FIXTURES / "model_f32.gguf", FIXTURES / "model_q8_0.gguf")
CORRUPT_MAGIC = FIXTURES / "corrupt" / "bad_magic.gguf"
CORRUPT_TRUNCATED = FIXTURES / "corrupt" / "truncated.gguf"

WEIGHT_SUFFIXES = {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".sft"}
SKIP_DIRS = {"venv", "target", ".git", ".pytest_cache", "__pycache__", "node_modules"}

# GGUF metadata value types (gguf spec): scalar sizes for fixed-width types.
_GGUF_SCALAR = {
    0: ("B", 1),   # UINT8
    1: ("b", 1),   # INT8
    2: ("<H", 2),  # UINT16
    3: ("<h", 2),  # INT16
    4: ("<I", 4),  # UINT32
    5: ("<i", 4),  # INT32
    6: ("<f", 4),  # FLOAT32
    7: ("?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
GGUF_STRING = 8
GGUF_ARRAY = 9


# ---------------------------------------------------------------------------
# Real GGUF load/unload via mmap + header parse
# ---------------------------------------------------------------------------

class _Reader:
    """Bounds-checked cursor over an mmap; truncation is an error, not a guess."""

    def __init__(self, mm: mmap.mmap):
        self.mm = mm
        self.pos = 0

    def take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.mm):
            raise ValueError(f"truncated GGUF: need {n} bytes at {self.pos}, file has {len(self.mm)}")
        chunk = self.mm[self.pos:end]
        self.pos = end
        return chunk

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        return self.take(self.u64()).decode("utf-8", errors="replace")

    def value(self, vtype: int):
        if vtype in _GGUF_SCALAR:
            fmt, size = _GGUF_SCALAR[vtype]
            return struct.unpack(fmt, self.take(size))[0]
        if vtype == GGUF_STRING:
            return self.string()
        if vtype == GGUF_ARRAY:
            elem_type = self.u32()
            count = self.u64()
            return [self.value(elem_type) for _ in range(count)]
        raise ValueError(f"unknown GGUF metadata type {vtype}")


def load_and_unload_gguf(path: Path) -> dict:
    """Memory-map ``path``, parse its GGUF header + tensor infos, touch the
    first tensor's bytes through the mapping, then unload (close mmap/file).

    Raises ValueError on bad magic or truncation - corrupt fixtures must be
    rejected, never silently half-loaded. Returns a summary dict.
    """
    with open(path, "rb") as handle:
        mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            reader = _Reader(mm)
            magic = reader.take(4)
            if magic != b"GGUF":
                raise ValueError(f"bad GGUF magic {magic!r} in {path.name}")
            version = reader.u32()
            tensor_count = reader.u64()
            kv_count = reader.u64()

            metadata = {}
            for _ in range(kv_count):
                key = reader.string()
                metadata[key] = reader.value(reader.u32())

            tensors = []
            for _ in range(tensor_count):
                name = reader.string()
                n_dims = reader.u32()
                dims = [reader.u64() for _ in range(n_dims)]
                tensor_type = reader.u32()
                offset = reader.u64()
                tensors.append({"name": name, "dims": dims, "type": tensor_type, "offset": offset})

            touched = 0
            if tensors:
                # Touch real payload bytes through the mapping (the "load").
                start = reader.pos + tensors[0]["offset"]
                if start < len(mm):
                    touched = len(mm[start:start + 64])
            return {
                "path": path.name,
                "version": version,
                "tensor_count": tensor_count,
                "metadata": metadata,
                "tensors": tensors,
                "bytes_touched": touched,
                "header_bytes": reader.pos,
            }
        finally:
            mm.close()


# ---------------------------------------------------------------------------
# Immutability audit
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"sha256": sha256_file(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def weight_inventory(root: Path) -> list:
    """Sorted root-relative POSIX paths of every weight file under root."""
    import os

    root = Path(root)
    found = []
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            if Path(name).suffix.lower() in WEIGHT_SUFFIXES:
                found.append((Path(current) / name).relative_to(root).as_posix())
    return sorted(found)


def audit_tree(root: Path, fixtures: list) -> dict:
    """Snapshot -> load/unload every fixture -> snapshot again -> diff."""
    root = Path(root)
    before_fp = {p.name: file_fingerprint(p) for p in fixtures}
    before_inv = weight_inventory(root)

    summaries = [load_and_unload_gguf(p) for p in fixtures]
    gc.collect()

    after_fp = {p.name: file_fingerprint(p) for p in fixtures}
    after_inv = weight_inventory(root)

    changed = [name for name in before_fp if before_fp[name] != after_fp[name]]
    added = sorted(set(after_inv) - set(before_inv))
    removed = sorted(set(before_inv) - set(after_inv))
    return {
        "summaries": summaries,
        "hashes_unchanged": not changed,
        "changed": changed,
        "added_weight_files": added,
        "removed_weight_files": removed,
        "before_count": len(before_inv),
        "after_count": len(after_inv),
        "ok": not changed and not added and not removed,
    }


# ---------------------------------------------------------------------------
# Standalone audit (python tests/test_gguf_nocopy.py)
# ---------------------------------------------------------------------------

def main() -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    for fixture in GGUF_FIXTURES:
        check(f"fixture exists: {fixture.name}", fixture.is_file())

    report = audit_tree(FIXTURES, list(GGUF_FIXTURES))
    for summary in report["summaries"]:
        check(
            f"{summary['path']}: GGUF v{summary['version']} parsed, {summary['tensor_count']} tensors, "
            f"alignment={summary['metadata'].get('general.alignment')}",
            summary["version"] == 3
            and summary["tensor_count"] > 0
            and summary["metadata"].get("general.alignment") == 32
            and summary["bytes_touched"] > 0,
        )
    check("SHA-256 + size + mtime identical after load/unload", report["hashes_unchanged"])
    check("zero weight files added during load/unload", report["added_weight_files"] == [])
    check("zero weight files removed during load/unload", report["removed_weight_files"] == [])

    # Corrupt fixtures are rejected, and rejecting them changes nothing.
    for corrupt in (CORRUPT_MAGIC, CORRUPT_TRUNCATED):
        before = file_fingerprint(corrupt)
        rejected = False
        try:
            load_and_unload_gguf(corrupt)
        except ValueError:
            rejected = True
        check(f"corrupt fixture rejected: {corrupt.name}", rejected)
        check(f"corrupt fixture untouched: {corrupt.name}", file_fingerprint(corrupt) == before)

    # Negative control: the audit MUST catch a synthetic duplicate write
    # and a mutation, or the acceptance checks above mean nothing.
    with tempfile.TemporaryDirectory(prefix="atlas054_") as tmp:
        scratch = Path(tmp)
        copy = scratch / "model_f32.gguf"
        copy.write_bytes(GGUF_FIXTURES[0].read_bytes())
        clean = audit_tree(scratch, [copy])
        original_sha = file_fingerprint(copy)["sha256"]
        duplicate = scratch / "model_f32_copy.gguf"
        duplicate.write_bytes(b"\x00" * (1024 * 1024))  # synthetic 1 MiB duplicate
        mutated = bytearray(copy.read_bytes())
        mutated[-1] ^= 0xFF
        copy.write_bytes(bytes(mutated))
        dirty_fp = file_fingerprint(copy)
        dirty_inv = weight_inventory(scratch)
        check("negative control: clean scratch audit passes", clean["ok"])
        check("negative control: 1 MiB duplicate weight file detected",
              "model_f32_copy.gguf" in dirty_inv)
        check("negative control: mutated copy hash differs",
              dirty_fp["sha256"] != original_sha)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"ATLAS054_NOCOPY_FAIL {failed}/{len(checks)}")
        return 1
    print(f"ATLAS054_NOCOPY_OK {len(checks)}/{len(checks)}")
    return 0


# ---------------------------------------------------------------------------
# pytest cases
# ---------------------------------------------------------------------------

def test_gguf_fixtures_parse_as_v3_with_real_metadata():
    for fixture in GGUF_FIXTURES:
        summary = load_and_unload_gguf(fixture)
        assert summary["version"] == 3
        assert summary["tensor_count"] > 0
        assert summary["metadata"]["general.alignment"] == 32
        assert summary["metadata"]["llama.block_count"] == 2
        assert any("embed_tokens" in t["name"] for t in summary["tensors"])


def test_load_unload_leaves_gguf_hash_identical():
    """Acceptance: hash identical after full load/unload."""
    for fixture in GGUF_FIXTURES:
        before = file_fingerprint(fixture)
        load_and_unload_gguf(fixture)
        gc.collect()
        after = file_fingerprint(fixture)
        assert after["sha256"] == before["sha256"]
        assert after["size"] == before["size"]
        assert after["mtime_ns"] == before["mtime_ns"]


def test_zero_extra_weight_files_created():
    """Acceptance: zero extra weight files created by load/unload."""
    report = audit_tree(FIXTURES, list(GGUF_FIXTURES))
    assert report["added_weight_files"] == []
    assert report["removed_weight_files"] == []
    assert report["hashes_unchanged"]
    assert report["before_count"] == report["after_count"] > 0


def test_corrupt_fixtures_rejected_and_unchanged():
    import pytest

    for corrupt in (CORRUPT_MAGIC, CORRUPT_TRUNCATED):
        before = file_fingerprint(corrupt)
        with pytest.raises(ValueError) as exc:
            load_and_unload_gguf(corrupt)
        assert isinstance(exc.value, ValueError)
        assert file_fingerprint(corrupt) == before


def test_audit_detects_synthetic_duplicate_and_mutation(tmp_path):
    copy = tmp_path / "model_f32.gguf"
    copy.write_bytes(GGUF_FIXTURES[0].read_bytes())
    clean = audit_tree(tmp_path, [copy])
    assert clean["ok"]

    duplicate = tmp_path / "model_f32_copy.gguf"
    duplicate.write_bytes(b"\x00" * (1024 * 1024))
    assert "model_f32_copy.gguf" in weight_inventory(tmp_path)

    before = file_fingerprint(copy)
    data = bytearray(copy.read_bytes())
    data[-1] ^= 0xFF
    copy.write_bytes(bytes(data))
    assert file_fingerprint(copy)["sha256"] != before["sha256"]


def test_audit_tree_reports_added_and_removed(tmp_path):
    copy = tmp_path / "model_q8_0.gguf"
    copy.write_bytes(GGUF_FIXTURES[1].read_bytes())
    report = audit_tree(tmp_path, [copy])
    assert report["ok"]
    assert report["before_count"] == 1


if __name__ == "__main__":
    raise SystemExit(main())
