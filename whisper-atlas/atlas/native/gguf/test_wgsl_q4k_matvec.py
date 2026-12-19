"""GPU tests for atlas/native/gguf/wgsl_q4k_matvec.py (ATLAS3-013-R2).

Every GPU result is compared with an independent numpy decode of Q4_K followed
by a float64 matrix-vector product. The decode is itself cross-checked against
the reference llama.cpp gguf-py dequantizer when that package is on disk.
Runs on a real WebGPU adapter (Vulkan on this machine); no llama.cpp process.

Run:  python -I atlas\\native\\gguf\\test_wgsl_q4k_matvec.py   (prints ATLAS3-013-R2 PASS)
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import wgsl_q4k_matvec as k  # noqa: E402

REF_GGUF_PY = Path(r"C:\Users\Kelly\Desktop\Projects\WhisperAgentPure\app\src\main\cpp\llama.cpp\gguf-py")


def ref_decode_q4k(weight_bytes: bytes, rows: int, cols: int) -> np.ndarray:
    """Independent numpy Q4_K decoder following ggml's dequantize_row_q4_K."""
    blocks = cols // k.QK_K
    buf = np.frombuffer(weight_bytes, dtype=np.uint8).reshape(rows * blocks, k.BLOCK_BYTES)
    out = np.zeros((rows * blocks, k.QK_K), dtype=np.float64)
    for bi in range(rows * blocks):
        blk = buf[bi]
        d = float(np.frombuffer(blk[0:2].tobytes(), dtype=np.float16)[0])
        dmin = float(np.frombuffer(blk[2:4].tobytes(), dtype=np.float16)[0])
        sc = blk[4:16]
        qs = blk[16:144]

        def scale_min(j):
            if j < 4:
                return int(sc[j] & 63), int(sc[j + 4] & 63)
            s = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4)
            m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)
            return int(s), int(m)

        for j in range(4):
            s1, m1 = scale_min(2 * j)
            s2, m2 = scale_min(2 * j + 1)
            for l in range(32):
                q = int(qs[32 * j + l])
                out[bi, 64 * j + l] = d * s1 * (q & 0x0F) - dmin * m1
                out[bi, 64 * j + 32 + l] = d * s2 * (q >> 4) - dmin * m2
    return out.reshape(rows, cols)


def random_q4k(rows: int, cols: int, seed: int) -> bytes:
    rng = random.Random(seed)
    nb = rows * (cols // k.QK_K)
    raw = bytearray()
    for _ in range(nb):
        blk = bytearray(rng.randrange(256) for _ in range(k.BLOCK_BYTES))
        blk[0:4] = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.25, 0.25)], dtype=np.float16).tobytes()
        raw += blk
    return bytes(raw)


@unittest.skipUnless((REF_GGUF_PY / "gguf" / "quants.py").exists(), "reference gguf-py not present")
class DecoderAgainstReferenceTests(unittest.TestCase):
    def test_numpy_decoder_matches_reference_dequantizer(self):
        sys.path.insert(0, str(REF_GGUF_PY))
        try:
            from gguf.quants import dequantize  # type: ignore
            from gguf.constants import GGMLQuantizationType  # type: ignore
        finally:
            sys.path.pop(0)
        rows, cols = 5, 512
        raw = random_q4k(rows, cols, seed=11)
        ref = dequantize(np.frombuffer(raw, dtype=np.uint8).reshape(rows * 2, k.BLOCK_BYTES),
                         GGMLQuantizationType.Q4_K).reshape(rows, cols)
        np.testing.assert_allclose(ref_decode_q4k(raw, rows, cols), ref.astype(np.float64),
                                   rtol=1e-5, atol=1e-4)


class GpuMatVecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = k.Q4KMatVec()
        except k.MatVecError as exc:
            raise unittest.SkipTest(f"no GPU available: {exc}")
        cls.adapter = cls.kernel.adapter_name

    def _check(self, rows, cols, seed):
        raw = random_q4k(rows, cols, seed)
        x = np.random.default_rng(seed).standard_normal(cols).astype(np.float32)
        got = self.kernel.matvec(raw, rows, cols, x)
        want = ref_decode_q4k(raw, rows, cols) @ x.astype(np.float64)
        self.assertEqual(got.shape, (rows,))
        np.testing.assert_allclose(got.astype(np.float64), want, rtol=1e-4, atol=1e-3)

    def test_single_row_single_block(self):
        self._check(rows=1, cols=256, seed=1)

    def test_rows_not_multiple_of_workgroup_exercise_bounds_guard(self):
        self._check(rows=130, cols=512, seed=2)  # 3 workgroups, last one partial

    def test_wide_matrix_many_blocks_per_row(self):
        self._check(rows=64, cols=1024, seed=3)

    def test_zero_weights_give_zero_output(self):
        raw = bytes(3 * 144)
        y = self.kernel.matvec(raw, 3, 256, np.ones(256, dtype=np.float32))
        np.testing.assert_array_equal(y, np.zeros(3, dtype=np.float32))

    def test_one_hot_input_selects_one_column(self):
        rows, cols = 70, 256
        raw = random_q4k(rows, cols, seed=4)
        x = np.zeros(cols, dtype=np.float32)
        x[37] = 1.0
        got = self.kernel.matvec(raw, rows, cols, x)
        want = ref_decode_q4k(raw, rows, cols)[:, 37]
        np.testing.assert_allclose(got.astype(np.float64), want, rtol=1e-4, atol=1e-4)

    def test_repeat_calls_are_deterministic(self):
        raw = random_q4k(70, 256, seed=5)
        x = np.random.default_rng(5).standard_normal(256).astype(np.float32)
        a = self.kernel.matvec(raw, 70, 256, x)
        b = self.kernel.matvec(raw, 70, 256, x)
        np.testing.assert_array_equal(a, b)

    def test_launcher_reports_a_real_adapter(self):
        self.assertTrue(self.adapter)
        self.assertTrue(self.kernel.backend)


class ValidationTests(unittest.TestCase):
    def test_cols_must_be_whole_superblocks(self):
        with self.assertRaises(k.MatVecError):
            k.validate_problem(bytes(144), 1, 100, np.zeros(100, dtype=np.float32))

    def test_weight_length_must_match_shape(self):
        with self.assertRaises(k.MatVecError):
            k.validate_problem(bytes(143), 1, 256, np.zeros(256, dtype=np.float32))

    def test_x_must_be_float32_with_right_shape(self):
        with self.assertRaises(k.MatVecError):
            k.validate_problem(bytes(144), 1, 256, np.zeros(256, dtype=np.float64))
        with self.assertRaises(k.MatVecError):
            k.validate_problem(bytes(144), 1, 256, np.zeros(128, dtype=np.float32))

    def test_non_finite_x_rejected(self):
        x = np.zeros(256, dtype=np.float32)
        x[3] = np.nan
        with self.assertRaises(k.MatVecError):
            k.validate_problem(bytes(144), 1, 256, x)

    def test_bad_dimensions_rejected(self):
        x = np.zeros(256, dtype=np.float32)
        for rows, cols in ((0, 256), (-1, 256), (1, 0), (True, 256), (1.0, 256)):
            with self.assertRaises(k.MatVecError, msg=repr((rows, cols))):
                k.validate_problem(bytes(144), rows, cols, x)

    def test_valid_problem_returns_block_count(self):
        self.assertEqual(
            k.validate_problem(bytes(144 * 4), 2, 512, np.zeros(512, dtype=np.float32)), 2
        )

    def test_gpu_call_rejects_bad_shape_before_dispatch(self):
        try:
            kernel = k.Q4KMatVec()
        except k.MatVecError as exc:
            self.skipTest(f"no GPU: {exc}")
        with self.assertRaises(k.MatVecError):
            kernel.matvec(bytes(144), 1, 256, np.zeros(255, dtype=np.float32))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-013-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
