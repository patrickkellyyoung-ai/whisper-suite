"""Numerical tests for atlas/native/gguf/q5k_unpack.py (ATLAS3-006-R2).

Checks the unpacker three ways:
  1. hand-computed blocks (scales, mins, high bits, nibble order),
  2. structural rejection (wrong sizes, non-finite headers),
  3. randomised blocks against the reference llama.cpp gguf-py dequantizer.

Run:  python -I atlas\\native\\gguf\\test_q5k_unpack.py   (prints ATLAS3-006-R2 PASS)
"""

from __future__ import annotations

import random
import struct
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import q5k_unpack as q5  # noqa: E402

REF_GGUF_PY = Path(r"C:\Users\Kelly\Desktop\Projects\WhisperAgentPure\app\src\main\cpp\llama.cpp\gguf-py")


def block(d=0.0, dmin=0.0, scale_bytes=None, qh=None, qs=None) -> bytes:
    buf = bytearray(q5.BLOCK_BYTES)
    struct.pack_into("<ee", buf, 0, d, dmin)
    if scale_bytes is not None:
        buf[4:16] = bytes(scale_bytes)
    if qh is not None:
        buf[16:48] = bytes(qh)
    if qs is not None:
        buf[48:176] = bytes(qs)
    return bytes(buf)


class HandComputedTests(unittest.TestCase):
    def test_all_zero_block_decodes_to_zero(self):
        self.assertEqual(q5.unpack_q5k(bytes(q5.BLOCK_BYTES), q5.QK_K), [0.0] * q5.QK_K)

    def test_low_nibble_code_uses_scale_zero(self):
        scales = [1] + [0] * 11          # scale[0] = 1
        qs = [1] + [0] * 127             # first low nibble = 1
        vals = q5.unpack_q5k(block(d=2.0, scale_bytes=scales, qs=qs), q5.QK_K)
        self.assertEqual(vals[0], 2.0)   # d * scale * code = 2 * 1 * 1
        self.assertEqual(vals[1], 0.0)

    def test_high_bit_adds_sixteen_to_low_nibble(self):
        scales = [1] + [0] * 11
        qh = [1] + [0] * 31              # u1 bit of group 0 for lane 0
        qs = [0] * 128
        vals = q5.unpack_q5k(block(d=1.0, scale_bytes=scales, qh=qh, qs=qs), q5.QK_K)
        self.assertEqual(vals[0], 16.0)  # code 0 + high bit 16
        self.assertEqual(vals[1], 0.0)

    def test_high_nibble_uses_second_subblock_scale(self):
        scales = [0, 3] + [0] * 10       # sub-block 1 has scale 3
        qs = [0x20] + [0] * 127          # high nibble of lane 0 = 2
        vals = q5.unpack_q5k(block(d=1.0, scale_bytes=scales, qs=qs), q5.QK_K)
        self.assertEqual(vals[32], 3.0 * 2)   # weight 32 belongs to sub-block 1

    def test_minimum_is_subtracted(self):
        # For j < 4: scale = q[j] & 63 and min = q[j+4] & 63, so scale[0] = 1 and min[0] = 2.
        scale_bytes = [1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]
        vals = q5.unpack_q5k(block(d=1.0, dmin=0.5, scale_bytes=scale_bytes, qs=[0] * 128), q5.QK_K)
        self.assertAlmostEqual(vals[0], 1.0 * 1 * 0 - 0.5 * 2)  # -1.0
        self.assertAlmostEqual(vals[32], 0.0 - 0.0)

    def test_six_bit_scale_packing_for_high_sub_blocks(self):
        # Sub-block 4: scale = (q[8] & 0xF) | ((q[0] >> 6) << 4). Use q[0]=0x40 (bits 6-7 = 1) and q[8]=0x05.
        scale_bytes = [0x40, 0, 0, 0, 0, 0, 0, 0, 0x05, 0, 0, 0]
        self.assertEqual(q5._scale_min_k4(4, scale_bytes)[0], 5 | (1 << 4))  # 21
        qs = [0] * 128
        qs[64] = 0x01                    # group 2 low nibble lane 0 -> sub-block 4
        vals = q5.unpack_q5k(block(d=1.0, scale_bytes=scale_bytes, qs=qs), q5.QK_K)
        self.assertEqual(vals[128], 21.0)

    def test_multi_block_tensor_is_concatenated_in_order(self):
        a = block(d=1.0, scale_bytes=[1] + [0] * 11, qs=[1] + [0] * 127)
        b = block(d=3.0, scale_bytes=[1] + [0] * 11, qs=[2] + [0] * 127)
        vals = q5.unpack_q5k(a + b, 2 * q5.QK_K)
        self.assertEqual(vals[0], 1.0)
        self.assertEqual(vals[q5.QK_K], 6.0)


class StructureTests(unittest.TestCase):
    def test_block_size_is_176_bytes(self):
        self.assertEqual(q5.BLOCK_BYTES, 176)
        self.assertEqual(2 + 2 + q5.SCALE_BYTES + 32 + 128, q5.BLOCK_BYTES)

    def test_wrong_block_length_rejected(self):
        with self.assertRaises(q5.Q5KError):
            q5.unpack_q5k_block(bytes(175))

    def test_element_count_must_be_whole_blocks(self):
        with self.assertRaises(q5.Q5KError):
            q5.unpack_q5k(bytes(q5.BLOCK_BYTES), 100)

    def test_buffer_must_match_element_count(self):
        with self.assertRaises(q5.Q5KError):
            q5.unpack_q5k(bytes(q5.BLOCK_BYTES * 2), q5.QK_K)

    def test_negative_element_count_rejected(self):
        with self.assertRaises(q5.Q5KError):
            q5.unpack_q5k(b"", -256)

    def test_non_finite_header_rejected(self):
        buf = bytearray(q5.BLOCK_BYTES)
        buf[0:2] = struct.pack("<e", float("inf"))
        with self.assertRaises(q5.Q5KError):
            q5.unpack_q5k_block(bytes(buf))

    def test_codes_and_scales_stay_in_range(self):
        rng = random.Random(7)
        raw = bytes(rng.randrange(256) for _ in range(q5.BLOCK_BYTES))
        raw = raw[:0] + struct.pack("<ee", 0.5, 0.25) + raw[4:]
        blk = q5.unpack_q5k_block(raw)
        self.assertTrue(all(0 <= c <= 31 for c in blk.codes))
        self.assertTrue(all(0 <= s <= 63 for s in blk.scales + blk.mins))
        self.assertEqual(len(blk.codes), q5.QK_K)


def _ref_dequantize():
    sys.path.insert(0, str(REF_GGUF_PY))
    try:
        from gguf.quants import dequantize  # type: ignore
        from gguf.constants import GGMLQuantizationType  # type: ignore
        import numpy as np  # type: ignore
    finally:
        sys.path.pop(0)
    return dequantize, GGMLQuantizationType, np


@unittest.skipUnless((REF_GGUF_PY / "gguf" / "quants.py").exists(), "reference gguf-py not present")
class ReferenceCrossCheckTests(unittest.TestCase):
    def test_random_blocks_match_reference_dequantizer(self):
        dequantize, QType, np = _ref_dequantize()
        rng = random.Random(2026)
        n_blocks = 24
        raw = bytearray()
        for _ in range(n_blocks):
            blk = bytearray(rng.randrange(256) for _ in range(q5.BLOCK_BYTES))
            struct.pack_into("<ee", blk, 0, rng.uniform(-2, 2), rng.uniform(-1, 1))
            raw += blk
        ref = dequantize(np.frombuffer(bytes(raw), dtype=np.uint8).reshape(n_blocks, q5.BLOCK_BYTES),
                         QType.Q5_K).reshape(-1)
        mine = np.array(q5.unpack_q5k(bytes(raw), n_blocks * q5.QK_K), dtype=np.float64)
        self.assertEqual(mine.shape, ref.shape)
        np.testing.assert_allclose(mine, ref.astype(np.float64), rtol=1e-5, atol=1e-4)

    def test_reference_agrees_on_extreme_code_patterns(self):
        dequantize, QType, np = _ref_dequantize()
        patterns = [
            bytes(q5.BLOCK_BYTES),
            bytes([0xFF]) * q5.BLOCK_BYTES,
            bytes([0xAA]) * q5.BLOCK_BYTES,
        ]
        for pat in patterns:
            blk = bytearray(pat)
            struct.pack_into("<ee", blk, 0, 0.75, 0.125)
            ref = dequantize(np.frombuffer(bytes(blk), dtype=np.uint8).reshape(1, q5.BLOCK_BYTES),
                             QType.Q5_K).reshape(-1)
            mine = np.array(q5.unpack_q5k(bytes(blk), q5.QK_K), dtype=np.float64)
            np.testing.assert_allclose(mine, ref.astype(np.float64), rtol=1e-5, atol=1e-4)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-006-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
