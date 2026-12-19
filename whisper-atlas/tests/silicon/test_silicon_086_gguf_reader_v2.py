"""SILICON-086 acceptance: zero-copy mmap GGUF v2/v3 parser.

Builds synthetic GGUF v2 and v3 files byte-for-byte, then verifies
metadata decoding (all scalar/array types), tensor-info parsing,
alignment handling, absolute offsets, derived tensor sizes for
quantized block layouts, zero-copy views into the mmap, and loud
rejection of bad magic / unsupported versions / truncation.

Run: python tests/silicon/test_silicon_086_gguf_reader_v2.py
"""
from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.gguf_reader_v2 import (  # noqa: E402
    GgufParseError, GgufReaderV2, tensor_nbytes,
)
from atlas.silicon.nvrtc_driver import get_driver  # noqa: E402


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_gguf(version: int, alignment: int = 32) -> bytes:
    tensors = [
        # name, dims, type, payload
        ("tok_emb.weight", (64, 32), 0, struct.pack("<2048f", *[float(i % 64) for i in range(2048)])),
        ("blk.0.attn_q.weight", (32,), 8, bytes(range(34))),   # Q8_0 one block
        ("blk.0.ffn_gate.weight", (256, 4), 12, bytes([7]) * 144 * 4),  # Q4_K 4 blocks... dims 1024 elems = 4 blocks*256
    ]
    # tensor payloads sized to their derived byte counts
    tensors[2] = ("blk.0.ffn_gate.weight", (1024,), 12, bytes([7]) * (144 * 4))
    kv = b"".join([
        _s("general.architecture") + struct.pack("<I", 8) + _s("llama"),
        _s("general.name") + struct.pack("<I", 8) + _s("synthetic-test"),
        _s("general.file_type") + struct.pack("<Ii", 4, 15),
        _s("general.alignment") + struct.pack("<II", 4, alignment),
        _s("llama.block_count") + struct.pack("<IQ", 10, 4),
        _s("llama.context_length") + struct.pack("<II", 4, 4096),
        _s("llama.embedding_length") + struct.pack("<Ii", 5, 32),
        _s("llama.rope.freq_base") + struct.pack("<If", 6, 500000.0),
        _s("llama.attention.head_count") + struct.pack("<II", 4, 8),
        _s("tokenizer.ggml.model") + struct.pack("<I", 8) + _s("gpt2"),
        _s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3)
        + _s("hi") + _s("there") + _s("friend"),
        _s("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, 2)
        + struct.pack("<f", 0.5) + struct.pack("<f", -1.25),
        _s("custom.enabled") + struct.pack("<IB", 7, 1),
        _s("custom.ratio") + struct.pack("<Id", 12, 0.125),
        _s("small.u8") + struct.pack("<IB", 0, 200),
        _s("small.i16") + struct.pack("<Ih", 3, -7),
    ])
    kv_count = 16
    header = b"GGUF" + struct.pack("<IQQ", version, len(tensors), kv_count) + kv
    infos = b""
    rel = 0
    payloads = b""
    for name, dims, tid, payload in tensors:
        infos += _s(name)
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<IQ", tid, rel)
        pad = -rel % alignment
        payloads += b"\x00" * pad
        rel += pad
        payloads += payload
        rel += len(payload)
    head = header + infos
    pad = -len(head) % alignment
    return head + b"\x00" * pad + payloads, tensors


def write_tmp(td, data: bytes) -> Path:
    p = Path(td) / "model.gguf"
    p.write_bytes(data)
    return p


def test_v3_parse_metadata_and_tensors():
    blob, tensors = build_gguf(3, alignment=32)
    with tempfile.TemporaryDirectory() as td:
        path = write_tmp(td, blob)
        with GgufReaderV2(path) as r:
            parsed = r.parse()
            assert parsed.version == 3 and parsed.alignment == 32
            md = parsed.metadata
            assert md["general.architecture"] == "llama"
            assert md["general.file_type"] == 15
            assert md["general.alignment"] == 32
            assert md["llama.block_count"] == 4
            assert md["llama.context_length"] == 4096
            assert md["llama.rope.freq_base"] == 500000.0
            assert md["tokenizer.ggml.tokens"] == ["hi", "there", "friend"]
            assert md["custom.enabled"] is True
            assert md["custom.ratio"] == 0.125
            assert md["small.u8"] == 200 and md["small.i16"] == -7
            assert r.tensor_names() == [t[0] for t in tensors]
            info = r.get_tensor("tok_emb.weight")
            assert info.dims == (64, 32) and info.type_name == "F32"
            assert info.offset == parsed.data_start + info.rel_offset
            assert info.offset % 32 == 0
            assert r.tensor_bytes("tok_emb.weight") == tensors[0][3]
            assert r.tensor_bytes("blk.0.attn_q.weight") == tensors[1][3]


def test_v2_and_custom_alignment():
    blob, _ = build_gguf(2, alignment=64)
    with tempfile.TemporaryDirectory() as td:
        path = write_tmp(td, blob)
        with GgufReaderV2(path) as r:
            parsed = r.parse()
            assert parsed.version == 2 and parsed.alignment == 64
            assert parsed.data_start % 64 == 0
            assert r.get_tensor("tok_emb.weight").offset == parsed.data_start


def test_zero_copy_view_is_mmap_backed():
    blob, _ = build_gguf(3)
    with tempfile.TemporaryDirectory() as td:
        path = write_tmp(td, blob)
        with GgufReaderV2(path) as r:
            view = r.tensor_view("tok_emb.weight")
            assert isinstance(view, memoryview)
            # the view's underlying object is the live mmap, not a copy
            assert view.obj is r._mmap
            # mutating the file through the mmap is visible next read
            info = r.get_tensor("tok_emb.weight")
            r._mmap[info.offset:info.offset + 4] = struct.pack("<f", 999.0)
            assert struct.unpack("<f", bytes(view[:4]))[0] == 999.0
            view.release()


def test_tensor_nbytes_quantized_sizes():
    assert tensor_nbytes(0, (64, 32)) == 64 * 32 * 4          # F32
    assert tensor_nbytes(8, (32,)) == 34                       # Q8_0 block
    assert tensor_nbytes(8, (64,)) == 68
    assert tensor_nbytes(2, (32,)) == 18                       # Q4_0
    assert tensor_nbytes(12, (256,)) == 144                    # Q4_K superblock
    assert tensor_nbytes(14, (512,)) == 420                    # Q6_K x2
    try:
        tensor_nbytes(8, (10,))                                # not block-aligned
    except GgufParseError:
        pass
    else:
        raise AssertionError("expected GgufParseError for misaligned element count")


def test_corrupt_files_rejected():
    blob, _ = build_gguf(3)
    cases = {
        "bad magic": b"NOPE" + blob[4:],
        "bad version": blob[:4] + struct.pack("<I", 9) + blob[8:],
        "truncated header": blob[:20],
        "truncated tensor info": blob[:150],
    }
    with tempfile.TemporaryDirectory() as td:
        for label, data in cases.items():
            p = write_tmp(td, data)
            try:
                with GgufReaderV2(p) as r:
                    r.parse()
            except GgufParseError:
                pass
            else:
                raise AssertionError(f"expected GgufParseError for {label}")
        try:
            GgufReaderV2(Path(td) / "missing.gguf")
        except GgufParseError:
            pass
        else:
            raise AssertionError("expected GgufParseError for missing file")


def test_missing_tensor_raises():
    blob, _ = build_gguf(3)
    with tempfile.TemporaryDirectory() as td:
        with GgufReaderV2(write_tmp(td, blob)) as r:
            try:
                r.get_tensor("nope.weight")
            except GgufParseError as e:
                assert "nope.weight" in str(e)
            else:
                raise AssertionError("expected GgufParseError for missing tensor")


def test_gpu_bridge_live():
    import torch
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-086 PASS: gguf reader v2 ({len(tests)} tests) - zero-copy mmap parse")
    print("SILICON086_GGUF_READER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
