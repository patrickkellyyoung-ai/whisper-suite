"""I-Quant numerical accuracy & edge-case suite (ATLAS-342).

Tests NaN/Inf/subnormal scale handling, zero blocks, and misaligned tail
blocks across IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, and IQ2_XS.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from atlas.quant.i_quants import (
    dequantize_iq2_s,
    dequantize_iq2_xs,
    dequantize_iq3_s,
    dequantize_iq3_xxs,
    dequantize_iq4_nl,
    dequantize_iq4_xs,
)


ALL_IQUANTS = [
    ("IQ4_NL", dequantize_iq4_nl, 18, 32),
    ("IQ4_XS", dequantize_iq4_xs, 136, 256),
    ("IQ3_S", dequantize_iq3_s, 110, 256),
    ("IQ3_XXS", dequantize_iq3_xxs, 98, 256),
    ("IQ2_S", dequantize_iq2_s, 82, 256),
    ("IQ2_XS", dequantize_iq2_xs, 74, 256),
]


def test_zero_blocks() -> None:
    for name, fn, bsize, nelem in ALL_IQUANTS:
        out = fn(bytes(bsize), nelem)
        assert out.shape == (nelem,), f"{name}: bad shape"
        assert np.all(out == 0.0), f"{name}: zero block produced non-zero"
        assert np.isfinite(out).all(), f"{name}: zero block produced non-finite"


def test_subnormal_scales() -> None:
    subnormal = np.array([1e-6], dtype=np.float16).tobytes()
    for name, fn, bsize, nelem in ALL_IQUANTS:
        buf = bytearray(bsize)
        buf[0:2] = subnormal
        out = fn(buf, nelem)
        assert np.isfinite(out).all(), f"{name}: subnormal scale produced non-finite"


def test_nan_inf_scales_no_crash() -> None:
    for scale_val in (np.nan, np.inf, -np.inf):
        scale_bytes = np.array([scale_val], dtype=np.float16).tobytes()
        for name, fn, bsize, nelem in ALL_IQUANTS:
            buf = bytearray(bsize)
            buf[0:2] = scale_bytes
            out = fn(buf, nelem)
            assert out.shape == (nelem,), f"{name}: crashed on {scale_val}"


def test_misaligned_and_truncated_blocks() -> None:
    for name, fn, bsize, nelem in ALL_IQUANTS:
        # Misaligned element count
        raised = False
        try:
            fn(bytes(bsize), nelem + 1)
        except ValueError:
            raised = True
        assert raised, f"{name}: expected ValueError for misaligned num_elements"

        # Truncated buffer
        raised_trunc = False
        try:
            fn(bytes(bsize - 1), nelem)
        except ValueError:
            raised_trunc = True
        assert raised_trunc, f"{name}: expected ValueError for truncated buffer"


def main() -> int:
    test_zero_blocks()
    test_subnormal_scales()
    test_nan_inf_scales_no_crash()
    test_misaligned_and_truncated_blocks()
    print("ATLAS-342_IQUANT_ACCURACY_PASS: all edge cases passed without crashes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
