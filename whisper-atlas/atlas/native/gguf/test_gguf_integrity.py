"""Tests for GGUF checksum & corrupted-block detector (ATLAS3-032)."""

import json
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gguf_integrity as gi  # noqa: E402


def _align(n, a):
    return (n + a - 1) // a * a


def _str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key, vtype, raw):
    return _str(key) + struct.pack("<I", vtype) + raw


def _build_gguf(tensors, *, alignment=32, version=3, offsets=None,
                extra_kv=b"", extra_kv_count=0):
    """Build a synthetic GGUF image.

    Each tensor is (name, dims_tuple, ggml_type, raw_bytes).
    ``offsets`` optionally overrides the relative offsets per tensor.
    """
    n = len(tensors)
    kvs = []
    if alignment != 32 or extra_kv_count == 0:
        kvs.append(_kv("general.alignment", 4, struct.pack("<I", alignment)))
        kvs.append(_kv("general.architecture", 8, _str("llama")))
        kvs.append(_kv("general.name", 8, _str("synthetic")))
    kv_blob = extra_kv + b"".join(kvs)
    kv_count = extra_kv_count + len(kvs)

    if offsets is None:
        cur = 0
        offsets = []
        for _name, _dims, _t, raw in tensors:
            cur = _align(cur, alignment)
            offsets.append(cur)
            cur += len(raw)

    table = b""
    for (name, dims, ggml_type, _raw), off in zip(tensors, offsets):
        table += _str(name)
        table += struct.pack("<I", len(dims))
        for d in dims:
            table += struct.pack("<Q", d)
        table += struct.pack("<I", ggml_type)
        table += struct.pack("<Q", off)

    header = gi.GGUF_MAGIC + struct.pack("<I", version) + struct.pack(
        "<Q", n) + struct.pack("<Q", kv_count) + kv_blob + table
    data_offset = _align(len(header), alignment)
    total_end = data_offset
    for off, (_n, _d, _t, raw) in zip(offsets, tensors):
        total_end = max(total_end, data_offset + off + len(raw))
    buf = bytearray(total_end)
    buf[:len(header)] = header
    for off, (_n, _d, _t, raw) in zip(offsets, tensors):
        start = data_offset + off
        buf[start:start + len(raw)] = raw
    return bytes(buf)


def _sample_tensors():
    f32 = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    q8 = bytes(range(34))
    return [
        ("token_embd.weight", (4,), 0, f32),
        ("blk.0.attn_q.weight", (32,), 8, q8),
    ]


def test_valid_file_and_report():
    data = _build_gguf(_sample_tensors())
    report = gi.verify_gguf_bytes(data)
    assert report.ok and report.issues == []
    assert report.tensor_count == 2
    assert report.version == 3 and report.alignment == 32
    assert report.file_sha256 == gi.sha256_hex(data)
    by_name = {t.name: t for t in report.tensors}
    assert set(by_name) == {"token_embd.weight", "blk.0.attn_q.weight"}
    assert by_name["blk.0.attn_q.weight"].n_bytes == 34
    assert by_name["blk.0.attn_q.weight"].n_elements == 32
    assert by_name["token_embd.weight"].sha256 == gi.sha256_hex(
        struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))


def test_manifest_build_save_load_roundtrip(tmp_path):
    data = _build_gguf(_sample_tensors())
    manifest = gi.build_manifest_bytes(data, block_size=16)
    assert manifest.tensor_count == 2
    assert manifest.file_sha256 == gi.sha256_hex(data)
    assert len(manifest.tensors["blk.0.attn_q.weight"]["blocks"]) == 3  # 34 bytes / 16

    path = tmp_path / "model.gguf"
    path.write_bytes(data)
    mpath = gi.write_manifest(path, block_size=16)
    assert mpath.exists()
    loaded = gi.GGUFManifest.from_json_file(mpath)
    assert loaded.tensors == manifest.tensors
    report = gi.verify_gguf_file(path, auto_manifest=True)
    assert report.ok and report.issues == []
    assert report.tensor_count == 2

    # verify against an explicit mapping as well
    assert gi.verify_gguf_bytes(data, json.loads(json.dumps(manifest.as_dict()))).ok


def test_corrupted_byte_localised_to_block():
    tensors = _sample_tensors()
    data = bytearray(_build_gguf(tensors))
    manifest = gi.build_manifest_bytes(bytes(data), block_size=16)
    # Locate second tensor and flip a byte in its second 16-byte block.
    rep = gi.verify_gguf_bytes(bytes(data))
    t2 = next(t for t in rep.tensors if t.name == "blk.0.attn_q.weight")
    data[t2.file_offset + 20] ^= 0x01
    bad = gi.verify_gguf_bytes(bytes(data), manifest, block_size=16)
    assert not bad.ok
    codes = {i.code for i in bad.issues}
    assert "corrupted_block" in codes and "file_sha256_mismatch" in codes
    corrupt = next(i for i in bad.issues if i.code == "corrupted_block")
    assert corrupt.tensor == "blk.0.attn_q.weight" and corrupt.block_index == 1
    assert corrupt.offset == t2.file_offset + 16


def test_truncated_and_bad_header():
    data = _build_gguf(_sample_tensors())
    trunc = gi.verify_gguf_bytes(data[:-10])
    assert not trunc.ok
    assert any(i.code == "tensor_out_of_bounds" for i in trunc.issues)

    tiny = gi.verify_gguf_bytes(b"GGUF")
    assert tiny.issues[0].code == "truncated"

    bad_magic = b"NOPE" + data[4:]
    rep = gi.verify_gguf_bytes(bad_magic)
    assert not rep.ok and rep.issues[0].code == "bad_magic"

    bad_version = bytearray(data)
    bad_version[4:8] = struct.pack("<I", 99)
    rep2 = gi.verify_gguf_bytes(bytes(bad_version))
    assert not rep2.ok and rep2.issues[0].code == "bad_version"

    # truncated in the middle of metadata
    mid = data[:30]
    assert not gi.verify_gguf_bytes(mid).ok


def test_tensor_structural_errors():
    tensors = _sample_tensors()
    # Unaligned second tensor offset (alignment 32, offset 5)
    unaligned = _build_gguf(tensors, offsets=[0, 5])
    rep = gi.verify_gguf_bytes(unaligned)
    assert any(i.code == "tensor_unaligned" for i in rep.issues)

    # Overlapping tensors: second starts at 0
    overlap = _build_gguf(tensors, offsets=[0, 0])
    rep2 = gi.verify_gguf_bytes(overlap)
    assert any(i.code == "tensor_overlap" for i in rep2.issues)

    # Unknown ggml type
    unknown = _build_gguf([("bad.weight", (4,), 99, b"\x01\x02\x03\x04")])
    rep3 = gi.verify_gguf_bytes(unknown)
    assert any(i.code == "unknown_ggml_type" for i in rep3.issues)

    # Q8_0 tensor with element count not divisible by block size 32
    bad_size = _build_gguf([("bad.weight", (30,), 8, bytes(34))])
    rep4 = gi.verify_gguf_bytes(bad_size)
    assert any(i.code == "bad_tensor_size" for i in rep4.issues)

    # Zero dimension shape
    zero_dim = _build_gguf([("bad.weight", (0,), 0, b"")])
    rep5 = gi.verify_gguf_bytes(zero_dim)
    assert any(i.code == "bad_tensor_shape" for i in rep5.issues)


def test_structural_errors_block_manifest_build():
    unaligned = _build_gguf(_sample_tensors(), offsets=[0, 5])
    with pytest.raises(gi.GGUFIntegrityError) as excinfo:
        gi.build_manifest_bytes(unaligned)
    assert excinfo.value.report.issues


def test_zero_and_ff_block_heuristics():
    zeros = _build_gguf([("z.weight", (16,), 0, bytes(64))])
    clean = gi.verify_gguf_bytes(zeros)
    assert clean.ok  # heuristics are off by default
    flagged = gi.verify_gguf_bytes(zeros, block_size=32, scan_heuristics=True)
    assert not flagged.ok
    z_issues = [i for i in flagged.issues if i.code == "zero_block"]
    assert len(z_issues) == 2 and z_issues[0].tensor == "z.weight"
    assert z_issues[1].block_index == 1

    ff = _build_gguf([("f.weight", (16,), 0, b"\xff" * 64)])
    flagged_ff = gi.verify_gguf_bytes(ff, block_size=32, scan_heuristics=True)
    assert any(i.code == "filled_block" for i in flagged_ff.issues)


def test_manifest_missing_extra_tensor_and_schema(tmp_path):
    data_a = _build_gguf(_sample_tensors())
    manifest_a = gi.build_manifest_bytes(data_a, block_size=16)
    data_b = _build_gguf([
        ("token_embd.weight", (4,), 0, struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)),
        ("blk.0.attn_q.weight", (32,), 8, bytes(range(34))),
        ("blk.0.attn_k.weight", (32,), 8, bytes(reversed(range(34)))),
    ])
    rep = gi.verify_gguf_bytes(data_b, manifest_a)
    codes = {i.code for i in rep.issues}
    assert "unexpected_tensor" in codes
    dropped = _build_gguf(_sample_tensors()[:1])
    rep2 = gi.verify_gguf_bytes(dropped, manifest_a)
    assert any(i.code == "missing_tensor" for i in rep2.issues)

    with pytest.raises(ValueError):
        gi.GGUFManifest({"schema": "wrong/v0"})
    with pytest.raises(ValueError):
        gi.GGUFManifest({"schema": gi.MANIFEST_SCHEMA, "block_size": 0})

    # Malformed manifest file yields a bad_manifest issue instead of crashing.
    bad_path = tmp_path / "bad_manifest.json"
    bad_path.write_text("{not json", encoding="utf-8")
    valid_path = tmp_path / "valid_manifest.json"
    gi.build_manifest_bytes(data_a, block_size=16).save(valid_path)
    rep3 = gi.verify_gguf_bytes(data_a, gi.GGUFManifest.from_json_file(valid_path))
    assert rep3.ok
    tmp_gguf = tmp_path / "bad_manifest.gguf"
    tmp_gguf.write_bytes(data_a)
    rep4 = gi.verify_gguf_file(tmp_gguf, manifest=bad_path)
    assert not rep4.ok and rep4.issues[0].code == "bad_manifest"


def test_strict_load_and_sidecar_gate(tmp_path):
    data = _build_gguf(_sample_tensors())
    model = tmp_path / "m.gguf"
    model.write_bytes(data)
    gi.write_manifest(model, block_size=16)
    report = gi.load_checked(model)
    assert report.ok
    assert report.raise_for_status() is report

    # Flip one byte in the tensor area -> load_checked must raise.
    corrupted = bytearray(data)
    rep = gi.verify_gguf_bytes(data)
    corrupted[rep.tensors[1].file_offset + 1] ^= 0xFF
    model.write_bytes(bytes(corrupted))
    with pytest.raises(gi.GGUFIntegrityError) as excinfo:
        gi.load_checked(model)
    assert any(i.code == "corrupted_block" for i in excinfo.value.report.issues)

    # No sidecar and no manifest: structural checks only.
    fresh = tmp_path / "fresh.gguf"
    fresh.write_bytes(data)
    assert gi.verify_gguf_file(fresh, auto_manifest=True).ok


def test_strict_flag_on_verify_bytes():
    bad = gi.verify_gguf_bytes(b"XXXX" * 10, strict=False)
    assert not bad.ok
    with pytest.raises(gi.GGUFIntegrityError):
        gi.verify_gguf_bytes(b"XXXX" * 10, strict=True)
