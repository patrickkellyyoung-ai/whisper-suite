"""K-Quant numerical parity & synthetic quantized block fixture tests."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.quant.quant_embedding import lookup_embedding_rows
from atlas.quant.rust_bridge import KQuantRustBridge


def test_q8_0_block_dequant_and_gemv_parity() -> None:
    """Verify Q8_0 block dequantization and GEMV parity against F32 reference."""
    bridge = KQuantRustBridge()
    block = struct.pack("<e", 0.25) + struct.pack("<32b", *([4] * 32))
    dequant = bridge.dequant_q8_0_block(block)
    assert len(dequant) == 32
    assert max(abs(v - 1.0) for v in dequant) < 1e-4

    x = [0.5] * 32
    gemv_out = bridge.gemv_f32([dequant], x)
    assert abs(gemv_out[0] - 16.0) < 1e-4


def test_quant_embedding_q8_0_row_parity() -> None:
    """Verify row-wise Q8_0 embedding lookup matches dequantized block."""
    row0 = struct.pack("<e", 0.5) + struct.pack("<32b", *([2] * 32))
    row1 = struct.pack("<e", 1.0) + struct.pack("<32b", *([3] * 32))
    rows = lookup_embedding_rows(row0 + row1, [1], hidden_dim=32, dtype="Q8_0")
    assert len(rows) == 1
    assert max(abs(v - 3.0) for v in rows[0]) < 1e-4


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("KQUANT_PARITY_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
