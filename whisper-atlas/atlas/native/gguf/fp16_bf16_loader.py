"""GGUF F16 & BF16 native tensor loader with IEEE-754 rounding.

Converts raw GGUF tensor bytes for the F16 (ggml type 1) and BF16 (ggml type 30)
formats into float32 numpy arrays, and encodes float32 values back to BF16 with
round-to-nearest-even. No llama.cpp or llama-server subprocess is involved.

Deliverable: whisper_atlas/atlas/native/gguf/fp16_bf16_loader.py
"""
from __future__ import annotations

import sys

import numpy as np

GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

_BF16_NAN_BITS = np.uint16(0x7FC0)


def f16_bytes_to_f32(raw: bytes, count: int) -> np.ndarray:
    """Decode `count` little-endian IEEE-754 binary16 values to float32."""
    if count < 0:
        raise ValueError("count must be non-negative")
    need = count * 2
    if len(raw) < need:
        raise ValueError(f"need {need} bytes for {count} F16 values, got {len(raw)}")
    half = np.frombuffer(raw, dtype="<f2", count=count)
    return half.astype(np.float32)


def f32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    """Encode float32 values as BF16 bit patterns (uint16), round-to-nearest-even.

    NaN inputs map to a quiet BF16 NaN so they never round into infinity.
    """
    arr = np.ascontiguousarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    out = rounded.astype(np.uint16)
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        out = np.where(nan_mask, _BF16_NAN_BITS, out).astype(np.uint16)
    return out


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """Decode BF16 bit patterns (uint16) to float32 exactly (lossless widening)."""
    arr = np.ascontiguousarray(bits, dtype=np.uint16)
    widened = arr.astype(np.uint32) << np.uint32(16)
    return widened.view(np.float32).copy()


def bf16_bytes_to_f32(raw: bytes, count: int) -> np.ndarray:
    """Decode `count` little-endian BF16 values from raw GGUF bytes to float32."""
    if count < 0:
        raise ValueError("count must be non-negative")
    need = count * 2
    if len(raw) < need:
        raise ValueError(f"need {need} bytes for {count} BF16 values, got {len(raw)}")
    bits = np.frombuffer(raw, dtype="<u2", count=count)
    return bf16_bits_to_f32(bits)


def load_tensor(raw: bytes, ggml_type: int, shape: tuple[int, ...]) -> np.ndarray:
    """Load a GGUF F16 or BF16 tensor into a float32 array of `shape`.

    GGUF stores dimensions innermost-first; the returned array uses the reversed
    order so that it matches the usual row-major numpy convention.
    """
    count = 1
    for dim in shape:
        if dim < 0:
            raise ValueError(f"negative dimension in shape {shape}")
        count *= dim
    if ggml_type == GGML_TYPE_F16:
        flat = f16_bytes_to_f32(raw, count)
    elif ggml_type == GGML_TYPE_BF16:
        flat = bf16_bytes_to_f32(raw, count)
    else:
        raise ValueError(f"fp16_bf16_loader does not handle ggml type {ggml_type}")
    return flat.reshape(tuple(reversed(shape))) if shape else flat.reshape(())


def main() -> int:
    """Self-check: round-trip known values through both formats."""
    f16_src = np.array([0.0, 1.0, -2.5, 65504.0], dtype="<f2")
    f16_out = load_tensor(f16_src.tobytes(), GGML_TYPE_F16, (4,))
    assert np.array_equal(f16_out, f16_src.astype(np.float32))

    bf_bits = f32_to_bf16_bits(np.array([1.0, -2.0, 0.5], dtype=np.float32))
    bf_out = load_tensor(bf_bits.astype("<u2").tobytes(), GGML_TYPE_BF16, (3,))
    assert np.array_equal(bf_out, np.array([1.0, -2.0, 0.5], dtype=np.float32))

    print("FP16_BF16_LOADER_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
