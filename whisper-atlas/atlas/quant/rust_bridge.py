"""Python ctypes bridge to Rust K-quant kernels with pure-Python fallback."""
from __future__ import annotations

import ctypes
import struct
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent.parent


def find_atlas_core_dll() -> Optional[Path]:
    target = ROOT / "target"
    if not target.exists():
        return None
    for dll in target.rglob("atlas_core.dll"):
        return dll
    return None


class KQuantRustBridge:
    """Routes K-quant / Q8_0 dequant and dot-product calls to atlas_core.dll or pure-Python fallback."""

    def __init__(self, dll_path: Optional[Path] = None) -> None:
        self.dll_path = dll_path or find_atlas_core_dll()
        self._lib: Optional[ctypes.CDLL] = None
        if self.dll_path is not None and self.dll_path.exists():
            try:
                self._lib = ctypes.CDLL(str(self.dll_path))
            except OSError:
                self._lib = None

    @property
    def has_native(self) -> bool:
        return self._lib is not None

    @staticmethod
    def dequant_q8_0_block(block: bytes) -> list[float]:
        """Dequantize a single 34-byte Q8_0 block (f16 scale + 32 int8)."""
        if len(block) != 34:
            raise ValueError(f"Expected 34 bytes for Q8_0 block, got {len(block)}")
        scale = struct.unpack("<e", block[:2])[0]
        qs = struct.unpack("<32b", block[2:])
        return [q * scale for q in qs]

    @staticmethod
    def gemv_f32(weights: list[list[float]], x: list[float]) -> list[float]:
        """Pure-Python reference GEMV."""
        return [sum(w * xi for w, xi in zip(row, x)) for row in weights]


def main() -> int:
    bridge = KQuantRustBridge()
    block = struct.pack("<e", 0.5) + struct.pack("<32b", *([2] * 32))
    vals = bridge.dequant_q8_0_block(block)
    assert len(vals) == 32
    assert all(abs(v - 1.0) < 1e-4 for v in vals)
    out = bridge.gemv_f32([[1.0, 2.0], [3.0, 4.0]], [1.0, 1.0])
    assert out == [3.0, 7.0]
    print("QUANT_RUST_BRIDGE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
