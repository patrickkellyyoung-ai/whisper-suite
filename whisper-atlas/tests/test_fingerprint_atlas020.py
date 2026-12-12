"""ATLAS-020 acceptance tests: canonical paths & partial fingerprints.

Acceptance (ticket text): "Fingerprints a fixture in <10ms without copying
or full-file allocation." These tests fingerprint the real golden fixture
shards, prove the sampler reads only its head/tail samples on a multi-MB
synthetic file, and prove the canonical-path round trip lands where it
started.
"""

import hashlib
import json
import time
from pathlib import Path

import pytest

from atlas.fingerprint import (
    DEFAULT_SAMPLE_SIZE,
    Fingerprint,
    canonical_key,
    canonical_path,
    fingerprint_files,
    fingerprint_path,
    partial_fingerprint,
    same_partial_fingerprint,
    shard_manifest_hash,
    verify_fingerprint,
)

WS = Path(__file__).resolve().parent.parent
GOLDEN = WS / "fixtures" / "golden_llama_tiny"
SHARDED = GOLDEN / "sharded_safetensors"
SINGLE = GOLDEN / "single_safetensors" / "model.safetensors"


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


# ---------------------------------------------------------------------------
# Canonical paths
# ---------------------------------------------------------------------------

def test_canonical_path_collapses_spellings(tmp_path):
    target = _write(tmp_path / "model.gguf", b"x" * 100)
    spellings = [
        str(target),
        str(tmp_path / "." / "model.gguf"),
        str(tmp_path / "sub" / ".." / "model.gguf"),
        str(target).replace("/", "\\"),
    ]
    canonical = {canonical_path(s) for s in spellings}
    assert len(canonical) == 1
    only = canonical.pop()
    # Round trip: feeding the canonical form back changes nothing.
    assert canonical_path(only) == only
    assert "\\" not in only, "canonical form uses POSIX separators"


def test_canonical_key_relative_to_root(tmp_path):
    nested = tmp_path / "shards" / "model-00001.safetensors"
    nested.parent.mkdir()
    nested.write_bytes(b"y" * 10)
    assert canonical_key(nested, root=tmp_path) == "shards/model-00001.safetensors"
    # Outside the root: stay absolute rather than faking a relative path.
    outside = canonical_key(nested, root=tmp_path / "elsewhere")
    assert outside.endswith("shards/model-00001.safetensors")
    assert "/" in outside


def test_canonical_path_accepts_relative_and_pathlib(tmp_path, monkeypatch):
    target = _write(tmp_path / "a.bin", b"z")
    monkeypatch.chdir(tmp_path)
    assert canonical_path("a.bin") == canonical_path(target)
    assert canonical_path(Path("a.bin")) == canonical_path(target)


# ---------------------------------------------------------------------------
# Partial fingerprint: samples, sizes, blind spot
# ---------------------------------------------------------------------------

def test_large_file_reads_only_two_samples(tmp_path):
    blob = _write(tmp_path / "big.bin", (bytes(range(256)) * (32 * 1024))[: 8 * 1024 * 1024])
    fp = partial_fingerprint(blob)
    assert fp.size == 8 * 1024 * 1024
    assert fp.bytes_read == 2 * DEFAULT_SAMPLE_SIZE, "must not read the file whole"
    assert fp.head_len == DEFAULT_SAMPLE_SIZE
    assert fp.tail_len == DEFAULT_SAMPLE_SIZE


def test_head_and_tail_hashes_match_independent_computation(tmp_path):
    data = bytes(range(256)) * 4000  # ~1 MiB, deterministic
    blob = _write(tmp_path / "model.gguf", data)
    fp = partial_fingerprint(blob, sample_size=4096)
    assert fp.head_sha256 == hashlib.sha256(data[:4096]).hexdigest()
    assert fp.tail_sha256 == hashlib.sha256(data[-4096:]).hexdigest()


def test_small_file_overlap_is_counted_once(tmp_path):
    blob = _write(tmp_path / "tiny.bin", b"abc" * 100)  # 300 bytes < one sample
    fp = partial_fingerprint(blob)
    full = hashlib.sha256(b"abc" * 100).hexdigest()
    assert fp.head_sha256 == full
    assert fp.tail_sha256 == full
    assert fp.bytes_read == 300
    assert fp.head_len == 300 and fp.tail_len == 300


def test_empty_file_fingerprints(tmp_path):
    blob = _write(tmp_path / "empty.bin", b"")
    fp = partial_fingerprint(blob)
    empty_hash = hashlib.sha256(b"").hexdigest()
    assert fp.size == 0
    assert fp.head_sha256 == empty_hash and fp.tail_sha256 == empty_hash
    assert fp.bytes_read == 0


def test_middle_byte_is_blind_spot_head_tail_are_not(tmp_path):
    data = bytearray(bytes(range(256)) * 8000)  # ~2 MiB
    blob = _write(tmp_path / "m.bin", bytes(data))
    base = partial_fingerprint(blob, sample_size=1024)

    data[len(data) // 2] ^= 0xFF
    blob.write_bytes(bytes(data))
    assert same_partial_fingerprint(base, partial_fingerprint(blob, sample_size=1024))

    data[0] ^= 0xFF
    blob.write_bytes(bytes(data))
    assert not same_partial_fingerprint(base, partial_fingerprint(blob, sample_size=1024))

    data[0] ^= 0xFF
    data[-1] ^= 0xFF
    blob.write_bytes(bytes(data))
    tail_mutated = partial_fingerprint(blob, sample_size=1024)
    assert tail_mutated.tail_sha256 != base.tail_sha256


def test_fingerprint_does_not_modify_the_file(tmp_path):
    blob = _write(tmp_path / "ro.bin", bytes(range(256)) * 5000)
    before = blob.stat()
    fp1 = partial_fingerprint(blob)
    after = blob.stat()
    assert fp1.size == before.st_size
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns, "fingerprinting must not write"


def test_missing_and_directory_inputs_rejected(tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        partial_fingerprint(tmp_path / "nope.bin")
    assert isinstance(exc.value, FileNotFoundError)
    with pytest.raises(NotADirectoryError) as exc:
        shard_manifest_hash(tmp_path / "nope.bin")
    assert isinstance(exc.value, NotADirectoryError)
    with pytest.raises(ValueError) as exc:
        partial_fingerprint(_write(tmp_path / "x.bin", b"1"), sample_size=0)


    assert isinstance(exc.value, ValueError)
# ---------------------------------------------------------------------------
# Acceptance: <10ms on the real fixture, no copy, no full allocation
# ---------------------------------------------------------------------------

def test_golden_fixture_fingerprints_under_10ms():
    assert SINGLE.is_file(), "golden single safetensors fixture must exist"
    durations = []
    for _ in range(7):
        started = time.perf_counter()
        fp = partial_fingerprint(SINGLE)
        durations.append((time.perf_counter() - started) * 1000.0)
    assert fp.size == SINGLE.stat().st_size
    assert min(durations) < 10.0, f"best of 7 runs must be <10ms, got {min(durations):.2f}ms"
    assert fp.bytes_read <= 2 * DEFAULT_SAMPLE_SIZE


def test_sharded_directory_manifest_matches_index():
    manifest, shards = shard_manifest_hash(SHARDED)
    index = json.loads((SHARDED / "model.safetensors.index.json").read_text(encoding="utf-8"))
    expected = tuple(sorted({v for v in index["weight_map"].values()}))
    assert shards == expected
    assert len(manifest) == 64
    dir_fp = fingerprint_path(SHARDED)
    assert dir_fp.manifest_sha256 == manifest
    assert dir_fp.shards == expected
    assert verify_fingerprint(SHARDED, dir_fp.fingerprint_id)


def test_verify_detects_a_changed_shard_head(tmp_path):
    shard_a = _write(tmp_path / "model-00001.safetensors", b"A" * 200_000)
    _write(tmp_path / "model-00002.safetensors", b"B" * 200_000)
    fp = fingerprint_path(tmp_path)
    assert verify_fingerprint(tmp_path, fp.fingerprint_id)
    data = bytearray(shard_a.read_bytes())
    data[0] ^= 0xFF
    shard_a.write_bytes(bytes(data))
    assert fingerprint_path(tmp_path).fingerprint_id != fp.fingerprint_id
    assert not verify_fingerprint(tmp_path, fp.fingerprint_id)


def test_fingerprint_files_is_order_independent(tmp_path):
    a = _write(tmp_path / "a.bin", b"A" * 5000)
    b = _write(tmp_path / "b.bin", b"B" * 5000)
    forward = fingerprint_files([a, b])
    backward = fingerprint_files([b, a])
    assert forward.fingerprint_id == backward.fingerprint_id
    assert forward.shards == ("a.bin", "b.bin")
    assert forward.size == 10_000


def test_fingerprint_id_shape_and_dict_round_trip(tmp_path):
    blob = _write(tmp_path / "m.bin", b"data" * 1000)
    fp = partial_fingerprint(blob)
    assert fp.fingerprint_id.startswith("atlas-fp-v1:")
    assert len(fp.fingerprint_id) == len("atlas-fp-v1:") + 64
    payload = fp.to_dict()
    assert payload["fingerprint_id"] == fp.fingerprint_id
    assert payload["size"] == fp.size
    assert isinstance(payload["shards"], list)


def test_same_partial_fingerprint_type_guard():
    with pytest.raises(TypeError) as exc:
        same_partial_fingerprint("nope", Fingerprint(0, "", "", 1, 0))
    assert isinstance(exc.value, TypeError)
