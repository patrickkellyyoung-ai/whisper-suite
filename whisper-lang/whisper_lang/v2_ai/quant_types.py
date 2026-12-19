"""Zero-copy read-only views over GGML Q4_K and Q8_0 packed blocks."""
from __future__ import annotations

import operator
import struct
import sys
from pathlib import Path

_LAYOUT = {"q4_k": (256, 144), "q8_0": (32, 34)}
_F16 = struct.Struct("<e")


class QuantBuffer:
    """Borrow contiguous packed bytes; decode only values explicitly requested.

    The exporter retains ownership. Changes by the exporter are visible;
    release this view and all its subviews before closing a mapped exporter.
    """

    def __init__(self, dtype: str, data: bytes | bytearray | memoryview):
        if dtype not in _LAYOUT:
            raise ValueError(f"unsupported packed type {dtype!r}")
        self.dtype = dtype
        self.block_values, self.block_bytes = _LAYOUT[dtype]
        with memoryview(data) as source:
            if not source.c_contiguous:
                raise ValueError("packed data must be contiguous")
            if source.nbytes % self.block_bytes:
                raise ValueError(f"{dtype} needs complete {self.block_bytes}-byte blocks")
            with source.cast("B") as octets:
                self._view = octets.toreadonly()

    def __enter__(self) -> QuantBuffer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._view.release()

    @property
    def blocks(self) -> int:
        return len(self._view) // self.block_bytes

    def __len__(self) -> int:
        return self.blocks * self.block_values

    def slice_blocks(self, start: int, count: int) -> QuantBuffer:
        start, count = operator.index(start), operator.index(count)
        if start < 0 or count < 0 or start + count > self.blocks:
            raise IndexError("packed block slice out of range")
        with self._view[start * self.block_bytes:(start + count) * self.block_bytes] as subview:
            return QuantBuffer(self.dtype, subview)

    def packed(self) -> memoryview:
        return self._view[:]

    def value_at(self, index: int) -> float:
        index = operator.index(index)
        if index < 0 or index >= len(self):
            raise IndexError("quantized element out of range")
        block, lane = divmod(index, self.block_values)
        base = block * self.block_bytes
        scale = _F16.unpack_from(self._view, base)[0]
        if self.dtype == "q8_0":
            raw = self._view[base + 2 + lane]
            return scale * (raw if raw < 128 else raw - 256)

        group, within = divmod(lane, 32)
        scales = base + 4
        if group < 4:
            gain = self._view[scales + group] & 63
            minimum = self._view[scales + group + 4] & 63
        else:
            low_bits = self._view[scales + group + 4]
            gain = (low_bits & 15) | ((self._view[scales + group - 4] >> 6) << 4)
            minimum = (low_bits >> 4) | ((self._view[scales + group] >> 6) << 4)
        packed = self._view[base + 16 + (group // 2) * 32 + within]
        weight = (packed >> (4 * (group % 2))) & 15
        min_scale = _F16.unpack_from(self._view, base + 2)[0]
        return scale * gain * weight - min_scale * minimum


def q4_k(data: bytes | bytearray | memoryview) -> QuantBuffer:
    return QuantBuffer("q4_k", data)


def q8_0(data: bytes | bytearray | memoryview) -> QuantBuffer:
    return QuantBuffer("q8_0", data)


__all__ = ["q4_k", "q8_0"]


def main() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[2] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_whisp2_015_quant_types.py")
    if suite.countTestCases() == 0 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("WHISP2_015_OK: packed Q4_K and Q8_0 views and Whisper std.quant verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
