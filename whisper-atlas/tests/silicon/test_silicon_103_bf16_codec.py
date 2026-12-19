"""SILICON-103: exact FP16/BF16 streaming and live CUDA parity tests."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.bf16_codec import (  # noqa: E402
    CodecError,
    compress_bytes,
    compress_stream,
    cuda_exponent_histogram,
    decompress_bytes,
    decompress_stream,
    exponent_histogram,
)

PASS_TOKEN = "SILICON_103_BF16_CODEC_PASS"
WORK = ROOT / "target" / "silicon_103_codec"


class ShortReader(io.BytesIO):
    """A stream that intentionally returns partial reads."""

    def read(self, size=-1):
        return super().read(min(size, 3) if size >= 0 else size)


class WriteOnlySink:
    def __init__(self):
        self.data = bytearray()

    def write(self, data):
        piece = bytes(data[:5])
        self.data.extend(piece)
        return len(piece)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_block_stream_round_trip_preserves_all_bits(dtype: str) -> None:
    seed = 211 if dtype == "fp16" else 212
    rng = np.random.default_rng(seed)
    words = rng.integers(0, 1 << 16, size=8195, dtype=np.uint16)
    # Include NaN payloads, infinities, signed zero, and common exponent values.
    words[:8] = np.array([0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E01, 0xFE17, 0x3C00, 0xBC00], dtype=np.uint16)
    raw = words.astype("<u2").tobytes()
    encoded = compress_bytes(raw, dtype=dtype, block_elements=257)
    decoded_dtype, restored = decompress_bytes(encoded)
    assert decoded_dtype == dtype
    assert restored == raw

    # Exercise arbitrary byte boundaries and a reader that short-reads the file.
    sink = io.BytesIO()
    chunks = (raw[i:i + size] for i, size in ((0, 1), (1, 7), (8, 1023), (1031, 819), (1850, len(raw))))
    stats = compress_stream(chunks, sink, dtype=dtype, block_elements=113)
    assert stats.elements == len(words) and stats.blocks > 1
    target = io.BytesIO()
    decode_stats = decompress_stream(ShortReader(sink.getvalue()), target)
    assert decode_stats.dtype == dtype and decode_stats.elements == len(words)
    assert target.getvalue() == raw


def test_exponent_transform_compresses_repeated_patterns_and_validates_input() -> None:
    raw = np.full(4096, 0x3F80, dtype="<u2").tobytes()
    encoded = compress_bytes(raw, dtype="bf16", block_elements=256)
    dtype, restored = decompress_bytes(encoded)
    assert dtype == "bf16" and restored == raw
    assert len(encoded) < len(raw)
    assert int(exponent_histogram(raw, "bf16").sum()) == 4096
    with pytest.raises(CodecError, match="partial 16-bit"):
        compress_bytes(b"\x01", dtype="fp16")
    with pytest.raises(CodecError, match="unsupported dtype"):
        compress_bytes(raw, dtype="fp32")


def test_writer_supports_nonseekable_short_write_streams() -> None:
    raw = np.arange(91, dtype="<u2").tobytes()
    sink = WriteOnlySink()
    stats = compress_stream((raw,), sink, dtype="fp16", block_elements=17)
    dtype, restored = decompress_bytes(bytes(sink.data))
    assert stats.dtype == dtype == "fp16"
    assert restored == raw


def test_rejects_bad_header_truncation_and_payload_corruption() -> None:
    raw = np.arange(128, dtype="<u2").tobytes()
    encoded = bytearray(compress_bytes(raw, dtype="fp16", block_elements=128))
    with pytest.raises(CodecError, match="unsupported codec header"):
        decompress_bytes(b"NOPE" + bytes(encoded[4:]))
    with pytest.raises(CodecError, match="truncated stream"):
        decompress_bytes(bytes(encoded[:-3]))
    encoded[20] ^= 0x40
    with pytest.raises(CodecError):
        decompress_bytes(bytes(encoded))


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_nvrtc_cuda_histogram_matches_cpu_oracle(dtype: str, monkeypatch) -> None:
    import torch
    from atlas.silicon import nvrtc_driver

    if not torch.cuda.is_available():
        pytest.skip("live CUDA device unavailable; CPU codec tests remain active")
    WORK.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(nvrtc_driver, "PTX_CACHE_DIR", WORK / "ptx_cache")
    # Distribute samples across exponent buckets and include edge bit patterns.
    words = np.arange(513, dtype=np.uint16) * np.uint16(127)
    words[:4] = np.array([0x0000, 0x7FFF, 0x8000, 0xFFFF], dtype=np.uint16)
    raw = words.astype("<u2").tobytes()
    gpu = cuda_exponent_histogram(raw, dtype)
    cpu = exponent_histogram(raw, dtype)
    np.testing.assert_array_equal(gpu, cpu)
    assert int(gpu.sum()) == len(words)
    print(f"NVRTC {dtype} exponent histogram verified on {torch.cuda.get_device_name(0)}")


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print(PASS_TOKEN)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
