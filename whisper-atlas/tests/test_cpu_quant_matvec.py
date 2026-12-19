"""Tests for ATLAS3-023-R2 CPU NumPy quantized Q4_K/Q6_K/Q8_0 MatVec."""
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from atlas.native.gguf.cpu_quant_matvec import (
    Q4_K_BYTES,
    Q6_K_BYTES,
    Q8_0_BYTES,
    dequantize_q4_k,
    dequantize_q6_k,
    dequantize_q8_0,
    quant_matvec,
)


class TestCpuQuantMatVec(unittest.TestCase):
    def test_q8_0_matvec(self) -> None:
        # 2 rows x 32 cols = 2 blocks of Q8_0
        scale = np.float16(0.5).tobytes()
        q_row0 = np.ones(32, dtype=np.int8).tobytes()
        q_row1 = (np.ones(32, dtype=np.int8) * 2).tobytes()
        w_bytes = scale + q_row0 + scale + q_row1
        x = np.ones(32, dtype=np.float32)

        y = quant_matvec(w_bytes, x, out_features=2, in_features=32, qtype="Q8_0")
        np.testing.assert_allclose(y, [16.0, 32.0], rtol=1e-4)

    def test_q4_k_and_q6_k_shapes_and_values(self) -> None:
        # 1 row x 256 cols = 1 block each
        q4_block = bytearray(Q4_K_BYTES)
        q4_block[0:2] = np.float16(1.0).tobytes()  # d = 1.0
        q4_block[4] = 1  # sc0 = 1
        q4_block[16:48] = bytes([0x02] * 32)  # low nibble = 2
        w4 = dequantize_q4_k(bytes(q4_block), 256)
        self.assertEqual(w4.shape, (256,))
        self.assertAlmostEqual(float(w4[0]), 2.0, places=4)

        x = np.ones(256, dtype=np.float32)
        y4 = quant_matvec(bytes(q4_block), x, out_features=1, in_features=256, qtype="Q4_K")
        self.assertEqual(y4.shape, (1,))

        q6_block = bytearray(Q6_K_BYTES)
        q6_block[208:210] = np.float16(0.25).tobytes()  # d = 0.25
        w6 = dequantize_q6_k(bytes(q6_block), 256)
        self.assertEqual(w6.shape, (256,))
        y6 = quant_matvec(bytes(q6_block), x, out_features=1, in_features=256, qtype="Q6_K")
        self.assertEqual(y6.shape, (1,))

    def test_error_cases(self) -> None:
        with self.assertRaises(ValueError):
            dequantize_q8_0(b"\x00" * Q8_0_BYTES, 30)
        with self.assertRaises(ValueError):
            quant_matvec(b"\x00" * 64, np.ones(32), 1, 32, qtype="UNKNOWN")


if __name__ == "__main__":
    res = unittest.main(exit=False)
    if res.result.wasSuccessful():
        print("PASS: ATLAS3-023-R2 cpu_quant_matvec.py Q8_0/Q4_K/Q6_K tests passed.")
    else:
        sys.exit(1)
