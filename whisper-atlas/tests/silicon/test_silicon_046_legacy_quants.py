"""Deterministic exact CPU-oracle suite for legacy GGML quant block decoders."""
from __future__ import annotations

import random
import struct
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.q4_0_cu import dequantize_q4_0, gemv_q4_0_f32, Q4_0_CU_SRC
from atlas.silicon.kernels.q8_0_cu import dequantize_q8_0, gemv_q8_0_f32, Q8_0_CU_SRC
from atlas.silicon.kernels.q4_1_q5_0_cu import (
    dequantize_q4_1, gemv_q4_1_f32, dequantize_q5_0, gemv_q5_0_f32,
    Q4_1_Q5_0_CU_SRC,
)
from atlas.silicon.kernels.q5_1_cu import dequantize_q5_1, gemv_q5_1_f32, Q5_1_CU_SRC


def _fixtures(blocks: int, seed: int) -> list[bytes]:
    rng = random.Random(seed)
    fixtures = []
    for block in range(blocks):
        d = 0.0625 * (block + 1)
        m = -0.125 * (block + 1)
        q4 = bytes(rng.randrange(256) for _ in range(16))
        qh = rng.getrandbits(32).to_bytes(4, "little")
        q8 = bytes(rng.randrange(0, 256) for _ in range(32))
        fixtures.append((struct.pack("<e", d) + q4, struct.pack("<e", d) + q8,
                         struct.pack("<ee", d, m) + q4,
                         struct.pack("<e", d) + qh + q4,
                         struct.pack("<ee", d, m) + qh + q4))
    return fixtures


def _decode_scalar(kind: str, raw: bytes) -> list[float]:
    """Independent struct/int decoder matching the documented GGML block layouts."""
    if kind == "Q4_0":
        d = struct.unpack_from("<e", raw)[0]
        packed = raw[2:18]
        qs = [((b & 15) - 8) for b in packed] + [((b >> 4) - 8) for b in packed]
        return [d * q for q in qs]
    if kind == "Q8_0":
        d = struct.unpack_from("<e", raw)[0]
        return [d * q for q in struct.unpack_from("<32b", raw, 2)]
    if kind == "Q4_1":
        d, m = struct.unpack_from("<ee", raw)
        packed = raw[4:20]
        qs = [b & 15 for b in packed] + [b >> 4 for b in packed]
        return [d * q + m for q in qs]
    if kind in ("Q5_0", "Q5_1"):
        offset = 2 if kind == "Q5_0" else 4
        d = struct.unpack_from("<e", raw)[0]
        m = 0.0 if kind == "Q5_0" else struct.unpack_from("<e", raw, 2)[0]
        high = int.from_bytes(raw[offset:offset + 4], "little")
        packed = raw[offset + 4:offset + 20]
        low = [b & 15 for b in packed] + [b >> 4 for b in packed]
        values = [((low[index] | (((high >> index) & 1) << 4)) - (16 if kind == "Q5_0" else 0))
                  for index in range(32)]
        return [d * q + m for q in values]
    raise ValueError(kind)


def _tensor(rows: list[bytes]) -> torch.Tensor:
    return torch.frombuffer(bytearray(b"".join(rows)), dtype=torch.uint8)


@pytest.mark.parametrize("kind,block_index,decoder,gemv", [
    ("Q4_0", 0, dequantize_q4_0, gemv_q4_0_f32),
    ("Q8_0", 1, dequantize_q8_0, gemv_q8_0_f32),
    ("Q4_1", 2, dequantize_q4_1, gemv_q4_1_f32),
    ("Q5_0", 3, dequantize_q5_0, gemv_q5_0_f32),
    ("Q5_1", 4, dequantize_q5_1, gemv_q5_1_f32),
])
def test_dequantization_and_gemv_match_scalar_byte_oracle(kind, block_index, decoder, gemv):
    # Six blocks = three rows, two complete 32-element blocks per row.
    fixture_rows = [item[block_index] for item in _fixtures(6, 0xA71 + block_index)]
    raw = _tensor(fixture_rows)
    expected = torch.tensor([value for row in fixture_rows for value in _decode_scalar(kind, row)], dtype=torch.float32)
    actual = decoder(raw, len(fixture_rows))
    assert torch.equal(actual, expected), f"{kind} dequantization differs from byte oracle"

    weights = expected.view(3, 64)
    activation = torch.tensor([((i * 7) % 19 - 9) / 8 for i in range(64)], dtype=torch.float32)
    actual_y = gemv(raw, activation, out_features=3, in_features=64)
    expected_y = torch.mv(weights, activation)
    assert torch.equal(actual_y, expected_y), f"{kind} GEMV differs from decoded reference"


def test_source_exports_all_five_real_device_kernels():
    for source, symbol in ((Q4_0_CU_SRC, "dequantize_q4_0_f32"),
                           (Q8_0_CU_SRC, "dequantize_q8_0_f32"),
                           (Q4_1_Q5_0_CU_SRC, "dequantize_q4_1_f32"),
                           (Q4_1_Q5_0_CU_SRC, "dequantize_q5_0_f32"),
                           (Q5_1_CU_SRC, "dequantize_q5_1_f32")):
        assert f"__global__ void {symbol}" in source


def main():
    # Execute every parametrized numeric case directly for runner_cli unit/smoke.
    for kind, index, decoder, gemv in (
        ("Q4_0", 0, dequantize_q4_0, gemv_q4_0_f32),
        ("Q8_0", 1, dequantize_q8_0, gemv_q8_0_f32),
        ("Q4_1", 2, dequantize_q4_1, gemv_q4_1_f32),
        ("Q5_0", 3, dequantize_q5_0, gemv_q5_0_f32),
        ("Q5_1", 4, dequantize_q5_1, gemv_q5_1_f32),
    ):
        test_dequantization_and_gemv_match_scalar_byte_oracle(
            kind, index, decoder, gemv
        )
    test_source_exports_all_five_real_device_kernels()
    print("SILICON-046 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
