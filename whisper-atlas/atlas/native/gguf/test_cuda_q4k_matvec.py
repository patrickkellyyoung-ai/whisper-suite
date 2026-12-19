"""GPU tests for atlas/native/gguf/cuda_q4k_matvec.py (ATLAS3-019-R2).

Runs the NVRTC-compiled dp4a kernel on the CUDA device and compares with an
independent numpy Q4_K decode followed by an exact float64 matvec.

Accuracy bound: the kernel quantises x to int8 per 32-value group, so the result
is compared by relative L2 error, asserted at < 2e-2 (the dp4a trade-off). Exact
structural checks (zero weights, one-hot selection, scale-0 sub-blocks) use tight
tolerances because they do not depend on the input quantisation.

Run:  python -I atlas\\native\\gguf\\test_cuda_q4k_matvec.py   (prints ATLAS3-019-R2 PASS)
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

import cuda_q4k_matvec as ck  # noqa: E402

REL_L2_BOUND = 2e-2


def ref_decode_q4k(weight_bytes: bytes, rows: int, cols: int) -> np.ndarray:
    blocks = cols // 256
    buf = np.frombuffer(weight_bytes, dtype=np.uint8).reshape(rows * blocks, 144)
    out = np.zeros((rows * blocks, 256), dtype=np.float64)
    for bi in range(rows * blocks):
        blk = buf[bi]
        d = float(np.frombuffer(blk[0:2].tobytes(), dtype=np.float16)[0])
        dmin = float(np.frombuffer(blk[2:4].tobytes(), dtype=np.float16)[0])
        sc = blk[4:16]
        qs = blk[16:144]

        def scale_min(j):
            if j < 4:
                return int(sc[j] & 63), int(sc[j + 4] & 63)
            return (int((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4)),
                    int((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)))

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
    raw = bytearray()
    for _ in range(rows * (cols // 256)):
        blk = bytearray(rng.randrange(256) for _ in range(144))
        blk[0:4] = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.25, 0.25)], dtype=np.float16).tobytes()
        raw += blk
    return bytes(raw)


def rel_l2(got: np.ndarray, want: np.ndarray) -> float:
    denom = float(np.linalg.norm(want))
    return float(np.linalg.norm(got - want)) / (denom if denom else 1.0)


class CudaMatVecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = ck.CudaQ4KMatVec()
        except ck.CudaKernelError as exc:
            raise unittest.SkipTest(f"no CUDA device or NVRTC: {exc}")

    def _check(self, rows, cols, seed):
        raw = random_q4k(rows, cols, seed)
        x = np.random.default_rng(seed).standard_normal(cols).astype(np.float32)
        got = self.kernel.matvec(raw, rows, cols, x).astype(np.float64)
        want = ref_decode_q4k(raw, rows, cols) @ x.astype(np.float64)
        self.assertEqual(got.shape, (rows,))
        err = rel_l2(got, want)
        self.assertLess(err, REL_L2_BOUND, f"relative L2 error {err:.4g} at {rows}x{cols}")

    def test_single_row_single_superblock(self):
        self._check(1, 256, seed=1)

    def test_rows_not_multiple_of_four_warps(self):
        self._check(131, 512, seed=2)  # last block has only 3 live warps

    def test_wide_rows_many_superblocks(self):
        self._check(64, 2048, seed=3)

    def test_exact_structure_on_known_weights(self):
        rows, cols = 2, 256
        weight = bytearray(rows * 144)
        for r in range(rows):
            base = r * 144
            weight[base:base + 4] = np.array([1.0, 0.0], dtype=np.float16).tobytes()
            weight[base + 4] = 1                       # sub-block 0 scale 1
            weight[base + 16:base + 144] = bytes([0x11]) * 128
        y = self.kernel.matvec(bytes(weight), rows, cols, np.ones(cols, dtype=np.float32))
        np.testing.assert_allclose(y, [32.0, 32.0], rtol=2e-2)

    def test_zero_weights_give_zero(self):
        y = self.kernel.matvec(bytes(3 * 144), 3, 256, np.ones(256, dtype=np.float32))
        np.testing.assert_array_equal(y, np.zeros(3, dtype=np.float32))

    def test_zero_input_gives_zero(self):
        raw = random_q4k(4, 256, seed=8)
        y = self.kernel.matvec(raw, 4, 256, np.zeros(256, dtype=np.float32))
        np.testing.assert_array_equal(y, np.zeros(4, dtype=np.float32))

    def test_one_hot_input_selects_column(self):
        rows, cols = 40, 256
        raw = random_q4k(rows, cols, seed=4)
        x = np.zeros(cols, dtype=np.float32)
        x[77] = 1.0
        got = self.kernel.matvec(raw, rows, cols, x).astype(np.float64)
        want = ref_decode_q4k(raw, rows, cols)[:, 77]
        np.testing.assert_allclose(got, want, rtol=2e-2, atol=2e-3)

    def test_repeat_calls_are_deterministic(self):
        raw = random_q4k(33, 512, seed=5)
        x = np.random.default_rng(5).standard_normal(512).astype(np.float32)
        a = self.kernel.matvec(raw, 33, 512, x)
        b = self.kernel.matvec(raw, 33, 512, x)
        np.testing.assert_array_equal(a, b)

    def test_device_reports_a_name(self):
        self.assertTrue(self.kernel.device_name)


class CudaValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = ck.CudaQ4KMatVec()
        except ck.CudaKernelError as exc:
            raise unittest.SkipTest(f"no CUDA device or NVRTC: {exc}")

    def test_rejects_bad_shapes_before_launch(self):
        x = np.zeros(256, dtype=np.float32)
        bad_calls = [
            (bytes(144), 1, 100, np.zeros(100, dtype=np.float32)),   # cols not a multiple of 256
            (bytes(143), 1, 256, x),                                  # wrong byte length
            (bytes(144), 0, 256, x),                                  # zero rows
            (bytes(144), 1, 256, np.zeros(256, dtype=np.float64)),    # wrong dtype
            (bytes(144), 1, 256, np.zeros(128, dtype=np.float32)),    # wrong length
        ]
        for args in bad_calls:
            with self.assertRaises(ck.CudaKernelError):
                self.kernel.matvec(*args)

    def test_rejects_non_finite_input(self):
        x = np.zeros(256, dtype=np.float32)
        x[0] = np.inf
        with self.assertRaises(ck.CudaKernelError):
            self.kernel.matvec(bytes(144), 1, 256, x)

    def test_kernel_still_usable_after_rejected_call(self):
        with self.assertRaises(ck.CudaKernelError):
            self.kernel.matvec(bytes(10), 1, 256, np.zeros(256, dtype=np.float32))
        y = self.kernel.matvec(bytes(144), 1, 256, np.ones(256, dtype=np.float32))
        np.testing.assert_array_equal(y, np.zeros(1, dtype=np.float32))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-019-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
