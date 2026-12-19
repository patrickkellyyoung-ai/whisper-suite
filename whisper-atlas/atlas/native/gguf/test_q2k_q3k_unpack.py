"""Numerical tests for atlas/native/gguf/q2k_q3k_unpack.py (ATLAS3-010-R2).

Checks the unpacker three ways:
  1. hand-computed Q2_K / Q3_K blocks (scales, mins, high bits, shifts, order),
  2. structural rejection (wrong sizes, non-finite headers, bad qtypes),
  3. randomised blocks against llama.cpp gguf-py reference dequantizers,
     plus parity checksum determinism.

Run:  python -I atlas\\native\\gguf\\test_q2k_q3k_unpack.py
Prints: ATLAS3-010-R2_OK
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

import q2k_q3k_unpack as qk  # noqa: E402

REF_GGUF_PY = Path(r"C:\Users\Kelly\Desktop\Projects\WhisperAgentPure\app\src\main\cpp\llama.cpp\gguf-py")


def q2_block(d=0.0, dmin=0.0, scales=None, qs=None) -> bytes:
    buf = bytearray(qk.Q2K_BLOCK_BYTES)
    if scales is not None:
        buf[0:16] = bytes(scales)
    if qs is not None:
        buf[16:80] = bytes(qs)
    struct.pack_into("<ee", buf, qk.Q2K_HDR_OFFSET, d, dmin)
    return bytes(buf)


def q3_block(d=0.0, hmask=None, qs=None, scales=None) -> bytes:
    buf = bytearray(qk.Q3K_BLOCK_BYTES)
    if hmask is not None:
        buf[0:32] = bytes(hmask)
    if qs is not None:
        buf[32:96] = bytes(qs)
    if scales is not None:
        buf[96:108] = bytes(scales)
    struct.pack_into("<e", buf, qk.Q3K_HDR_OFFSET, d)
    return bytes(buf)


class Q2HandComputedTests(unittest.TestCase):
    def test_all_zero_block_decodes_to_zero(self):
        self.assertEqual(qk.unpack_q2k(bytes(qk.Q2K_BLOCK_BYTES), qk.QK_K), [0.0] * qk.QK_K)

    def test_scale_and_two_bit_code(self):
        vals = qk.unpack_q2k(q2_block(d=2.0, scales=[1] + [0] * 15,
                                      qs=[1] + [0] * 63), qk.QK_K)
        self.assertEqual(vals[0], 2.0)     # d * scale1 * code1
        self.assertEqual(vals[1], 0.0)

    def test_min_is_subtracted_via_high_nibble(self):
        # scale byte 0 = 0x21 -> scale 1, min 2; dmin 0.5, code 0
        vals = qk.unpack_q2k(q2_block(d=1.0, dmin=0.5, scales=[0x21] + [0] * 15,
                                      qs=[0] * 64), qk.QK_K)
        self.assertAlmostEqual(vals[0], -1.0)   # 1*1*0 - 0.5*2
        self.assertAlmostEqual(vals[16], 0.0)   # sub-block 1 scale/min are 0

    def test_second_lane_block_uses_qs_plus_16_and_scale_one(self):
        scales = [0, 3] + [0] * 14
        qs = [0] * 16 + [1] + [0] * 47   # qs byte index 16 -> weight 16
        vals = qk.unpack_q2k(q2_block(d=1.0, scales=scales, qs=qs), qk.QK_K)
        self.assertEqual(vals[16], 3.0)   # d * scale[1] * code 1

    def test_shift_two_reads_weights_32_to_47(self):
        scales = [0, 0, 2] + [0] * 13   # sub-block 2 (weights 32..47)
        qs = [0] * 64
        qs[0] = 0x04                    # lane 0, bits 2-3 = 1
        vals = qk.unpack_q2k(q2_block(d=1.0, scales=scales, qs=qs), qk.QK_K)
        self.assertEqual(vals[32], 2.0)
        self.assertEqual(vals[0], 0.0)

    def test_shift_six_reads_weights_96_to_111(self):
        scales = [0] * 6 + [1, 0] + [0] * 8    # sub-block 6
        qs = [0] * 64
        qs[15] = 0xC0                          # lane 15, top two bits = 3
        vals = qk.unpack_q2k(q2_block(d=1.0, scales=scales, qs=qs), qk.QK_K)
        self.assertEqual(vals[96 + 15], 3.0)

    def test_second_half_starts_at_weight_128_and_scale_8(self):
        scales = [0] * 8 + [2, 0, 0, 0, 0, 0, 0, 0]
        qs = [0] * 32 + [1] + [0] * 31
        vals = qk.unpack_q2k(q2_block(d=1.0, scales=scales, qs=qs), qk.QK_K)
        self.assertEqual(vals[128], 2.0)
        self.assertEqual(vals[0], 0.0)

    def test_two_bit_codes_never_exceed_three(self):
        rng = random.Random(3)
        raw = bytes(rng.randrange(256) for _ in range(qk.Q2K_BLOCK_BYTES))
        raw = struct.pack("<ee", 0.5, 0.25) + raw[4:]
        blk = qk.unpack_q2k_block(raw)
        self.assertEqual(len(blk.quants), qk.QK_K)
        self.assertTrue(all(0 <= q <= 3 for q in blk.quants))

    def test_multi_block_tensor_is_concatenated(self):
        a = q2_block(d=1.0, scales=[1] + [0] * 15, qs=[1] + [0] * 63)
        b = q2_block(d=3.0, scales=[1] + [0] * 15, qs=[2] + [0] * 63)
        vals = qk.unpack_q2k(a + b, 2 * qk.QK_K)
        self.assertEqual(vals[0], 1.0)
        self.assertEqual(vals[qk.QK_K], 6.0)


class Q3HandComputedTests(unittest.TestCase):
    @staticmethod
    def _scales_for(scale_index: int, packed: int) -> list:
        """Build 12 raw scale bytes that decode scale_index to packed-32."""
        raw = [0] * 12
        low_or_high = packed & 0x0F
        high2 = (packed >> 4) & 0x03
        if scale_index < 8:
            raw[scale_index] |= low_or_high
        else:
            raw[scale_index - 8] |= (low_or_high << 4)
        raw[8 + (scale_index % 4)] |= high2 << (2 * (scale_index // 4))
        return raw

    def test_scale_packing_low_and_high_nibbles(self):
        raw = [0] * 12
        raw[0] = 0x21    # low nibble scale0=1, high nibble scale8=2
        raw[8] = 0x02    # high bits: scale0 +32 -> packed 33 (+1); scale8 +32? bit2-3 = 0 -> scale8 packed 2 (-30)
        unpacked = qk._unpack_q3k_scales(raw)
        self.assertEqual(unpacked[0], 1)
        self.assertEqual(unpacked[8], 2 - 32)

    def test_scale_high_bits_are_read_from_bytes_8_to_11(self):
        # Byte 8 packs high 2 bits for scales 0 (bits 0-1), 4 (bits 2-3),
        # 8 (bits 4-5) and 12 (bits 6-7).
        raw = [0] * 12
        raw[8] = 0x03 | (1 << 2) | (2 << 4) | (3 << 6)
        unpacked = qk._unpack_q3k_scales(raw)
        self.assertEqual(unpacked[0], (3 << 4) - 32)
        self.assertEqual(unpacked[4], (1 << 4) - 32)
        self.assertEqual(unpacked[8], (2 << 4) - 32)
        self.assertEqual(unpacked[12], (3 << 4) - 32)

    def test_signed_scale_range(self):
        raw0 = self._scales_for(0, 0)
        self.assertEqual(qk._unpack_q3k_scales(raw0)[0], -32)
        raw63 = self._scales_for(0, 63)
        self.assertEqual(qk._unpack_q3k_scales(raw63)[0], 31)
        raw32 = self._scales_for(15, 32)
        self.assertEqual(qk._unpack_q3k_scales(raw32)[15], 0)

    def test_hmask_set_keeps_low_code_clear_subtracts_four(self):
        scales = self._scales_for(0, 33)   # signed scale +1
        hmask = [0] * 32
        hmask[0] = 0b00000001              # lane 0 has high bit 1
        qs = [0] * 64
        qs[0] = 0x01                       # lane 0 low code 1
        qs[1] = 0x01                       # lane 1 low code 1, hmask bit 0 -> 1-4=-3
        vals = qk.unpack_q3k(q3_block(d=1.0, hmask=hmask, qs=qs, scales=scales), qk.QK_K)
        self.assertEqual(vals[0], 1.0)
        self.assertEqual(vals[1], -3.0)

    def test_shift_two_targets_subblock_two(self):
        scales = [0] * 12
        s = self._scales_for(2, 33)        # sub-block 2 = +1
        scales = s
        hmask = [0xFF] * 32
        qs = [0] * 64
        qs[0] = 0x04                       # shift 2, lane 0 = 1
        vals = qk.unpack_q3k(q3_block(d=2.0, hmask=hmask, qs=qs, scales=scales), qk.QK_K)
        self.assertEqual(vals[32], 2.0)    # weights 32..47 are sub-block 2

    def test_second_half_uses_hmask_bits_four_to_seven(self):
        scales = self._scales_for(8, 33)   # sub-block 8 = +1
        hmask = [0] * 32
        hmask[0] = 0x10                    # bit 4 set
        qs = [0] * 64
        qs[32] = 0x01                      # second qs half, lane 0
        vals = qk.unpack_q3k(q3_block(d=1.0, hmask=hmask, qs=qs, scales=scales), qk.QK_K)
        self.assertEqual(vals[128], 1.0)
        # first-half lane 0: scale0 = -32, hmask bit0 clear -> code -4
        self.assertEqual(vals[0], 128.0)

    def test_quants_stay_in_signed_range(self):
        rng = random.Random(11)
        raw = bytes(rng.randrange(256) for _ in range(qk.Q3K_BLOCK_BYTES))
        raw = raw[:qk.Q3K_HDR_OFFSET] + struct.pack("<e", 0.5)
        blk = qk.unpack_q3k_block(raw)
        self.assertEqual(len(blk.quants), qk.QK_K)
        self.assertTrue(all(-4 <= q <= 3 for q in blk.quants))
        self.assertTrue(all(s == 0 or s == 1 for s in blk.high_bits))


class StructureTests(unittest.TestCase):
    def test_block_sizes_match_ggml(self):
        self.assertEqual((qk.Q2K_BLOCK_BYTES, qk.Q3K_BLOCK_BYTES), (84, 110))

    def test_q2_wrong_block_length_rejected(self):
        with self.assertRaises(qk.GGUFUnpackError):
            qk.unpack_q2k_block(bytes(83))

    def test_q3_wrong_block_length_rejected(self):
        with self.assertRaises(qk.GGUFUnpackError):
            qk.unpack_q3k_block(bytes(111))

    def test_element_count_must_be_multiple_of_256(self):
        for fn in (qk.unpack_q2k, qk.unpack_q3k):
            with self.assertRaises(qk.GGUFUnpackError):
                fn(b"", 128)

    def test_buffer_size_must_match_elements(self):
        with self.assertRaises(qk.GGUFUnpackError):
            qk.unpack_q2k(bytes(qk.Q2K_BLOCK_BYTES * 2), qk.QK_K)
        with self.assertRaises(qk.GGUFUnpackError):
            qk.unpack_q3k(bytes(qk.Q3K_BLOCK_BYTES * 2), qk.QK_K)

    def test_negative_element_count_rejected(self):
        with self.assertRaises(qk.GGUFUnpackError):
            qk.unpack_q2k(b"", -256)

    def test_non_finite_scale_rejected(self):
        for maker, unpacker, off, fmt in (
            (bytearray(qk.Q2K_BLOCK_BYTES), qk.unpack_q2k_block, qk.Q2K_HDR_OFFSET, "<e"),
            (bytearray(qk.Q3K_BLOCK_BYTES), qk.unpack_q3k_block, qk.Q3K_HDR_OFFSET, "<e"),
        ):
            buf = bytearray(maker)
            struct.pack_into(fmt, buf, off, float("inf"))
            with self.assertRaises(qk.GGUFUnpackError):
                unpacker(bytes(buf))


class ParityTests(unittest.TestCase):
    def test_checksum_is_deterministic_and_value_sensitive(self):
        a = qk.parity_checksum([1.0, 2.0, 3.0])
        b = qk.parity_checksum([1.0, 2.0, 3.0])
        c = qk.parity_checksum([1.0, 2.0, 4.0])
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 64)

    def test_parity_report_for_q2_and_q3(self):
        q2 = q2_block(d=1.0, scales=[1] + [0] * 15, qs=[1] + [0] * 63)
        q3 = q3_block(d=1.0)
        r2 = qk.parity_check("Q2-K", q2, qk.QK_K)
        r3 = qk.parity_check("q3_k", q3, qk.QK_K)
        self.assertEqual((r2.qtype, r2.blocks, r2.elements), ("Q2_K", 1, 256))
        self.assertEqual((r3.qtype, r3.blocks, r3.elements), ("Q3_K", 1, 256))
        self.assertTrue(r2.all_finite and r3.all_finite)
        self.assertNotEqual(r2.checksum, r3.checksum)

    def test_parity_check_rejects_unsupported_qtype(self):
        with self.assertRaises(qk.GGUFUnpackError):
            qk.parity_check("Q4_K", bytes(qk.Q2K_BLOCK_BYTES), qk.QK_K)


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
    def _random_raw(self, rng, block_bytes, header_fmt, header_off, n_blocks=20):
        raw = bytearray()
        for _ in range(n_blocks):
            blk = bytearray(rng.randrange(256) for _ in range(block_bytes))
            struct.pack_into("<e", blk, header_off, rng.uniform(-2, 2))
            if header_fmt == "<ee":
                struct.pack_into("<e", blk, header_off + 2, rng.uniform(-1, 1))
            raw += blk
        return bytes(raw)

    def test_q2k_random_blocks_match_reference(self):
        dequantize, QType, np = _ref_dequantize()
        rng = random.Random(2026)
        n_blocks = 20
        raw = self._random_raw(rng, qk.Q2K_BLOCK_BYTES, "<ee", qk.Q2K_HDR_OFFSET, n_blocks)
        ref = dequantize(np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, qk.Q2K_BLOCK_BYTES),
                         QType.Q2_K).reshape(-1)
        mine = np.array(qk.unpack_q2k(raw, n_blocks * qk.QK_K), dtype=np.float64)
        self.assertEqual(mine.shape, ref.shape)
        np.testing.assert_allclose(mine, ref.astype(np.float64), rtol=1e-5, atol=1e-4)

    def test_q3k_random_blocks_match_reference(self):
        dequantize, QType, np = _ref_dequantize()
        rng = random.Random(4096)
        n_blocks = 20
        raw = self._random_raw(rng, qk.Q3K_BLOCK_BYTES, "<e", qk.Q3K_HDR_OFFSET, n_blocks)
        ref = dequantize(np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, qk.Q3K_BLOCK_BYTES),
                         QType.Q3_K).reshape(-1)
        mine = np.array(qk.unpack_q3k(raw, n_blocks * qk.QK_K), dtype=np.float64)
        self.assertEqual(mine.shape, ref.shape)
        np.testing.assert_allclose(mine, ref.astype(np.float64), rtol=1e-5, atol=1e-4)

    def test_extreme_patterns_match_reference(self):
        dequantize, QType, np = _ref_dequantize()
        cases = [
            ("Q2_K", qk.Q2K_BLOCK_BYTES, 0, qk.Q2K_HDR_OFFSET),
            ("Q3_K", qk.Q3K_BLOCK_BYTES, 1, qk.Q3K_HDR_OFFSET),
        ]
        for qname, size, hdr_count, off in cases:
            for byte in (0x00, 0xFF, 0xAA, 0x55, 0x7F):
                blk = bytearray([byte]) * size
                if hdr_count == 0:
                    struct.pack_into("<ee", blk, off, 0.75, 0.125)
                else:
                    struct.pack_into("<e", blk, off, 0.75)
                if qname == "Q2_K":
                    mine = np.array(qk.unpack_q2k(bytes(blk), qk.QK_K), dtype=np.float64)
                    ref = dequantize(np.frombuffer(bytes(blk), dtype=np.uint8).reshape(1, size),
                                     QType.Q2_K).reshape(-1)
                else:
                    mine = np.array(qk.unpack_q3k(bytes(blk), qk.QK_K), dtype=np.float64)
                    ref = dequantize(np.frombuffer(bytes(blk), dtype=np.uint8).reshape(1, size),
                                     QType.Q3_K).reshape(-1)
                np.testing.assert_allclose(mine, ref.astype(np.float64), rtol=1e-5, atol=1e-4)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-010-R2_OK")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
