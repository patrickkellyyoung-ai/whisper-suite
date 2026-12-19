"""Tests for KV-cache snapshot save and restore (ATLAS3-075)."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import kv_snapshot as ks  # noqa: E402


def cache(layers=2, seq=8, heads=2, dim=4, dtype=np.float32, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for layer in range(layers):
        for kind in ("k", "v"):
            out[f"l{layer}.{kind}"] = rng.standard_normal((seq, heads, dim)).astype(dtype)
    return out


def snap_of(tensors, session="s1", tokens=8, meta=None):
    return ks.Snapshot(session_id=session, token_count=tokens, tensors=tensors, meta=meta or {})


# ---- round trip -------------------------------------------------------------

def test_round_trip_preserves_every_tensor_exactly(tmp_path):
    c = cache()
    p = tmp_path / "s.kv"
    ks.save_snapshot(p, snap_of(c))
    back = ks.load_snapshot(p)
    assert back.session_id == "s1"
    assert back.token_count == 8
    assert set(back.tensors) == set(c)
    for name in c:
        np.testing.assert_array_equal(back.tensors[name], c[name])


def test_round_trip_float16(tmp_path):
    c = cache(dtype=np.float16)
    p = tmp_path / "h.kv"
    ks.save_snapshot(p, snap_of(c))
    back = ks.load_snapshot(p)
    assert back.tensors["l0.k"].dtype == np.float16
    np.testing.assert_array_equal(back.tensors["l0.k"], c["l0.k"])


def test_round_trip_keeps_shapes(tmp_path):
    c = {"x": np.zeros((3, 5, 7), dtype=np.float32)}
    p = tmp_path / "shape.kv"
    ks.save_snapshot(p, snap_of(c))
    assert ks.load_snapshot(p).tensors["x"].shape == (3, 5, 7)


def test_meta_is_round_tripped(tmp_path):
    p = tmp_path / "m.kv"
    ks.save_snapshot(p, snap_of(cache(), meta={"model": "qwen", "layers": 2}))
    assert ks.load_snapshot(p).meta == {"model": "qwen", "layers": 2}


def test_save_returns_payload_digest(tmp_path):
    p = tmp_path / "d.kv"
    digest = ks.save_snapshot(p, snap_of(cache()))
    assert len(digest) == 64
    header_len = int.from_bytes(p.read_bytes()[8:12], "little")
    header = json.loads(p.read_bytes()[12:12 + header_len])
    assert header["payload_sha256"] == digest


def test_restore_into_fills_existing_buffers(tmp_path):
    src = cache(seed=1)
    p = tmp_path / "r.kv"
    ks.save_snapshot(p, snap_of(src, tokens=5))
    dst = {k: np.zeros_like(v) for k, v in src.items()}
    tokens = ks.restore_into(ks.load_snapshot(p), dst)
    assert tokens == 5
    for name in src:
        np.testing.assert_array_equal(dst[name], src[name])


# ---- integrity ----------------------------------------------------------------

def test_flipped_payload_byte_is_detected(tmp_path):
    p = tmp_path / "c.kv"
    ks.save_snapshot(p, snap_of(cache()))
    raw = bytearray(p.read_bytes())
    raw[-1] ^= 0xFF
    p.write_bytes(bytes(raw))
    with pytest.raises(ks.SnapshotError, match="digest"):
        ks.load_snapshot(p)


def test_bad_magic_rejected(tmp_path):
    p = tmp_path / "b.kv"
    p.write_bytes(b"NOTKV!!!" + b"\x00" * 40)
    with pytest.raises(ks.SnapshotError, match="magic"):
        ks.load_snapshot(p)


def test_truncated_file_rejected(tmp_path):
    p = tmp_path / "t.kv"
    ks.save_snapshot(p, snap_of(cache()))
    p.write_bytes(p.read_bytes()[:20])
    with pytest.raises(ks.SnapshotError):
        ks.load_snapshot(p)


def test_truncated_payload_rejected(tmp_path):
    p = tmp_path / "tp.kv"
    ks.save_snapshot(p, snap_of(cache()))
    p.write_bytes(p.read_bytes()[:-16])
    with pytest.raises(ks.SnapshotError, match="digest"):
        ks.load_snapshot(p)


def test_unsupported_version_rejected(tmp_path):
    p = tmp_path / "v.kv"
    ks.save_snapshot(p, snap_of(cache()))
    raw = p.read_bytes()
    hlen = int.from_bytes(raw[8:12], "little")
    header = json.loads(raw[12:12 + hlen])
    header["format_version"] = 99
    new_head = json.dumps(header, sort_keys=True).encode()
    p.write_bytes(raw[:8] + len(new_head).to_bytes(4, "little") + new_head + raw[12 + hlen:])
    with pytest.raises(ks.SnapshotError, match="version"):
        ks.load_snapshot(p)


def test_corrupt_header_rejected(tmp_path):
    p = tmp_path / "ch.kv"
    ks.save_snapshot(p, snap_of(cache()))
    raw = bytearray(p.read_bytes())
    raw[12] = ord("#")
    p.write_bytes(bytes(raw))
    with pytest.raises(ks.SnapshotError, match="header"):
        ks.load_snapshot(p)


# ---- restore guards -------------------------------------------------------------

def test_restore_rejects_missing_buffer(tmp_path):
    p = tmp_path / "mb.kv"
    ks.save_snapshot(p, snap_of(cache()))
    snap = ks.load_snapshot(p)
    with pytest.raises(ks.SnapshotError, match="no buffer"):
        ks.restore_into(snap, {"l0.k": np.zeros((8, 2, 4), np.float32)})


def test_restore_rejects_shape_mismatch(tmp_path):
    p = tmp_path / "sm.kv"
    c = cache()
    ks.save_snapshot(p, snap_of(c))
    snap = ks.load_snapshot(p)
    dst = {k: np.zeros_like(v) for k, v in c.items()}
    dst["l0.k"] = np.zeros((4, 2, 4), np.float32)
    with pytest.raises(ks.SnapshotError, match="shape"):
        ks.restore_into(snap, dst)


def test_restore_rejects_dtype_mismatch(tmp_path):
    p = tmp_path / "dm.kv"
    c = cache(dtype=np.float32)
    ks.save_snapshot(p, snap_of(c))
    snap = ks.load_snapshot(p)
    dst = {k: np.zeros(v.shape, np.float16) for k, v in c.items()}
    with pytest.raises(ks.SnapshotError, match="dtype"):
        ks.restore_into(snap, dst)


# ---- writer guards and atomicity ----------------------------------------------------

def test_save_rejects_unsupported_dtype(tmp_path):
    with pytest.raises(ks.SnapshotError, match="dtype"):
        ks.save_snapshot(tmp_path / "x.kv", snap_of({"x": np.zeros(4, np.int64)}))


def test_save_rejects_empty_tensor_set(tmp_path):
    with pytest.raises(ks.SnapshotError, match="at least one"):
        ks.save_snapshot(tmp_path / "x.kv", snap_of({}))


def test_save_rejects_scalar_tensor(tmp_path):
    with pytest.raises(ks.SnapshotError, match="dimension"):
        ks.save_snapshot(tmp_path / "x.kv", snap_of({"s": np.float32(1.0)}))


def test_save_requires_session_id(tmp_path):
    with pytest.raises(ks.SnapshotError, match="session_id"):
        ks.save_snapshot(tmp_path / "x.kv", snap_of(cache(), session=""))


def test_save_rejects_negative_tokens(tmp_path):
    with pytest.raises(ks.SnapshotError, match="token_count"):
        ks.save_snapshot(tmp_path / "x.kv", snap_of(cache(), tokens=-1))


def test_failed_save_leaves_no_partial_file(tmp_path):
    p = tmp_path / "fail.kv"
    with pytest.raises(ks.SnapshotError):
        ks.save_snapshot(p, snap_of({}))
    assert not p.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_overwrite_replaces_previous_snapshot_atomically(tmp_path):
    p = tmp_path / "ow.kv"
    ks.save_snapshot(p, snap_of(cache(seed=1), tokens=1))
    ks.save_snapshot(p, snap_of(cache(seed=2), tokens=2))
    assert ks.load_snapshot(p).token_count == 2
    assert list(tmp_path.glob("*.tmp")) == []


def test_save_creates_missing_parent_folder(tmp_path):
    p = tmp_path / "deep" / "nested" / "s.kv"
    ks.save_snapshot(p, snap_of(cache()))
    assert p.exists()


def test_large_cache_round_trips(tmp_path):
    big = {"k": np.random.default_rng(3).standard_normal((512, 8, 64)).astype(np.float32)}
    p = tmp_path / "big.kv"
    ks.save_snapshot(p, snap_of(big, tokens=512))
    np.testing.assert_array_equal(ks.load_snapshot(p).tensors["k"], big["k"])


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-075-R2 PASS")
    raise SystemExit(code)
