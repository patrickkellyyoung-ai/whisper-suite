"""ATLAS-345: CUDA Q5_K on-the-fly dequant & GEMV, compared with the CPU reference on cuda:0.

CPU reference = ggml's own C ``dequantize_row_q5_K`` (ggml-base.dll from the local llama.cpp engine) followed by
a float64 matmul in NumPy.  Inputs are random valid blocks AND real Q5_K tensors read from a GGUF model on disk.
GPU memory is shared with other workloads: allocations here stay under ~30 MB.

Run: python tests/test_cuda_q5_k.py   (also valid under pytest; prints "ATLAS-345 PASS")
"""
from __future__ import annotations

import ctypes
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HAS_CUDA = torch.cuda.is_available()
ENGINE = Path(r"C:\Users\Kelly\Desktop\Projects\HermanBody\evals\engine")
REAL_MODEL = Path(r"C:\Users\Kelly\Desktop\Projects\Models\qwen3.5-9b-ud-q4-k-xl.gguf")
REAL_TENSOR = "blk.0.attn_gate.weight"   # Q5_K, ne = (4096 in, 4096 out)
BLOCK = 176


def _oracle_lib():
    os.add_dll_directory(str(ENGINE))
    return ctypes.CDLL(str(ENGINE / "ggml-base.dll"))


def oracle_decode(raw, numel: int) -> np.ndarray:
    lib = _oracle_lib()
    fn = lib.dequantize_row_q5_K
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    fn.restype = None
    buf = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint8))
    out = np.empty(numel, dtype=np.float32)
    fn(buf.ctypes.data, out.ctypes.data, numel)
    return out


def random_q5k(n_blocks: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, size=(n_blocks, BLOCK), dtype=np.uint8)
    b[:, 0:4] = rng.uniform(0.002, 0.05, size=(n_blocks, 2)).astype("<f2").view(np.uint8).reshape(n_blocks, 4)
    return b.tobytes()


def close(a, b, rtol):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return bool(np.allclose(a, b, rtol=rtol, atol=rtol * float(np.max(np.abs(b)) or 1.0)))


@unittest.skipUnless(HAS_CUDA, "CUDA not available")
class CudaQ5K(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from atlas.backends import cuda_q5_k as m
        cls.m = m
        torch.cuda.synchronize()

    @classmethod
    def tearDownClass(cls):
        torch.cuda.empty_cache()

    def dev_tensor_blocks(self, raw: bytes, device="cuda:0"):
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, BLOCK).to(device)

    # -- dequantization ------------------------------------------------------------
    def test_gpu_dequant_matches_ggml_on_random_blocks(self):
        raw = random_q5k(96, 1)
        got = self.m.dequant_q5_k(self.dev_tensor_blocks(raw)).cpu().numpy().reshape(-1)
        want = oracle_decode(raw, 96 * 256)
        self.assertTrue(close(got, want, 1e-6), float(np.max(np.abs(got - want))))
        self.assertGreater(float(np.std(want)), 0.0)

    def test_scale_min_unpack_matches_numpy_reference(self):
        from atlas.quant.iquant_dispatch import _scale_min_k4
        rng = np.random.default_rng(2)
        sc12 = rng.integers(0, 256, size=(200, 12), dtype=np.uint8)
        sc, mn = self.m.unpack_scales_mins(torch.from_numpy(sc12).cuda())
        wsc, wmn = _scale_min_k4(sc12)
        self.assertTrue(np.array_equal(sc.cpu().numpy(), wsc.astype(np.int32)))
        self.assertTrue(np.array_equal(mn.cpu().numpy(), wmn.astype(np.int32)))

    def test_negative_control_corrupted_high_bits_are_detected(self):
        raw = random_q5k(32, 3)
        arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(32, BLOCK)
        arr[:, 16:48] ^= 0xFF                                    # flip every 5th-bit plane
        bad = self.m.dequant_q5_k(self.dev_tensor_blocks(arr.tobytes())).cpu().numpy().reshape(-1)
        self.assertFalse(close(bad, oracle_decode(raw, 32 * 256), 1e-3))

    # -- linear projection ------------------------------------------------------------
    def test_linear_matches_cpu_reference_within_1e_3_on_cuda0(self):
        out_f, in_f = 192, 512
        raw = random_q5k(out_f * in_f // 256, 4)
        layer = self.m.Q5KLinear.from_packed("w", raw, (out_f, in_f), "cuda:0")
        self.assertEqual(layer.device, torch.device("cuda:0"))
        x = np.random.default_rng(5).normal(size=(3, in_f)).astype(np.float32)
        got = layer(torch.from_numpy(x).cuda()).cpu().numpy()
        want = x.astype(np.float64) @ oracle_decode(raw, out_f * in_f).astype(np.float64).reshape(out_f, in_f).T
        self.assertEqual(got.shape, (3, out_f))
        self.assertTrue(close(got, want, 1e-3), float(np.max(np.abs(got - want))))

    def test_real_q5_k_slice_from_disk(self):
        from atlas.sources.gguf_source import GgufTensorSource
        with GgufTensorSource(REAL_MODEL, packed_quants=True) as src:
            info = next(t for t in src.list_tensors() if t.name == REAL_TENSOR)
            self.assertEqual(info.dtype, "Q5_K")
            layer = self.m.Q5KLinear.from_gguf(src, REAL_TENSOR, "cuda:0", rows=64)
            view = src.read_tensor_view(REAL_TENSOR)
            raw = bytes(view[: 64 * (4096 // 256) * BLOCK]); view.release()
        self.assertEqual(layer.out_features, 64)
        w_ref = oracle_decode(raw, 64 * 4096).astype(np.float64).reshape(64, 4096)
        self.assertTrue(close(layer.dequantize().cpu().numpy(), w_ref, 1e-6))
        x = np.random.default_rng(6).normal(size=4096).astype(np.float32)
        got = layer(torch.from_numpy(x).cuda()).cpu().numpy()
        self.assertTrue(close(got, w_ref @ x.astype(np.float64), 1e-3))

    def test_full_real_layer_stays_packed_and_never_expands_to_dense(self):
        from atlas.sources.gguf_source import GgufTensorSource
        torch.cuda.empty_cache()
        with GgufTensorSource(REAL_MODEL, packed_quants=True) as src:
            layer = self.m.Q5KLinear.from_gguf(src, REAL_TENSOR, "cuda:0")           # 4096 x 4096
        self.assertEqual((layer.out_features, layer.in_features), (4096, 4096))
        dense_fp32 = 4096 * 4096 * 4
        self.assertEqual(layer.packed_bytes, 4096 * 16 * BLOCK)
        self.assertLess(layer.packed_bytes, dense_fp32 * 0.2)                       # ~5.5 bits/weight
        x = torch.randn(1, 4096, device="cuda:0")
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(0)
        before = torch.cuda.memory_allocated(0)
        y = layer(x)
        torch.cuda.synchronize()
        extra_peak = torch.cuda.max_memory_allocated(0) - before
        self.assertLess(extra_peak, dense_fp32 * 0.35, f"forward used {extra_peak} extra bytes: dense matrix was materialized")
        # correctness of the full layer against the CPU reference
        view_raw = layer.buf.data.cpu().numpy().tobytes()
        w_ref = oracle_decode(view_raw, 4096 * 4096).astype(np.float64).reshape(4096, 4096)
        self.assertTrue(close(y.cpu().numpy().reshape(-1), w_ref @ x.cpu().numpy().reshape(-1).astype(np.float64), 1e-3))
        del layer, y, x

    def test_half_precision_inputs(self):
        out_f, in_f = 64, 256
        raw = random_q5k(out_f, 7)
        layer = self.m.Q5KLinear.from_packed("w", raw, (out_f, in_f), "cuda:0")
        x = np.random.default_rng(8).normal(size=(2, in_f)).astype(np.float32)
        want = x.astype(np.float64) @ oracle_decode(raw, out_f * in_f).astype(np.float64).reshape(out_f, in_f).T
        for dt, rtol in ((torch.float16, 3e-2), (torch.bfloat16, 5e-2)):
            got = layer(torch.from_numpy(x).cuda().to(dt))
            self.assertEqual(got.dtype, dt)
            self.assertTrue(close(got.float().cpu().numpy(), want, rtol), dt)

    def test_chunking_does_not_change_the_result_and_is_deterministic(self):
        out_f, in_f = 80, 512
        raw = random_q5k(out_f * 2, 9)
        x = torch.randn(4, in_f, device="cuda:0")
        a = self.m.Q5KLinear.from_packed("w", raw, (out_f, in_f), "cuda:0")(x)
        one = self.m.Q5KLinear.from_packed("w", raw, (out_f, in_f), "cuda:0", chunk_elements=256)   # 1 row per chunk
        self.assertEqual(one.rows_per_chunk, 1)
        b = one(x)
        self.assertTrue(np.allclose(a.cpu().numpy(), b.cpu().numpy(), rtol=1e-4, atol=1e-4))
        self.assertTrue(torch.equal(a, self.m.Q5KLinear.from_packed("w", raw, (out_f, in_f), "cuda:0")(x)))

    def test_second_gpu(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("single GPU")
        raw = random_q5k(32, 10)
        layer = self.m.Q5KLinear.from_packed("w", raw, (32, 256), "cuda:1")
        self.assertEqual(layer.device, torch.device("cuda:1"))
        x = torch.randn(256, device="cuda:1")
        got = layer(x).cpu().numpy()
        want = oracle_decode(raw, 32 * 256).astype(np.float64).reshape(32, 256) @ x.cpu().numpy().astype(np.float64)
        self.assertTrue(close(got, want, 1e-3))

    # -- validation -------------------------------------------------------------------------
    def test_validation_errors(self):
        from atlas.backends.cuda_quant_buffer import CudaQuantBuffer
        from atlas.errors import InvalidModelError
        raw = random_q5k(4, 11)
        with self.assertRaises(InvalidModelError):
            self.m.Q5KLinear.from_packed("w", raw[:-1], (4, 256), "cuda:0")           # wrong byte count
        with self.assertRaises(InvalidModelError):
            self.m.Q5KLinear.from_packed("w", raw, (4, 200), "cuda:0")                # row not whole blocks
        with self.assertRaises(InvalidModelError):
            self.m.Q5KLinear(CudaQuantBuffer.from_packed_bytes("w", "Q4_K", (4, 256), raw, "cuda:0"))
        with self.assertRaises(InvalidModelError):
            self.m.Q5KLinear.from_packed("w", raw, (1024,), "cuda:0")                 # not 2-D
        with self.assertRaises(InvalidModelError):
            self.m.dequant_q5_k(torch.zeros(3, 100, dtype=torch.uint8))
        layer = self.m.Q5KLinear.from_packed("w", raw, (4, 256), "cuda:0")
        with self.assertRaises(ValueError):
            layer(torch.zeros(255, device="cuda:0"))                                   # wrong in_features
        with self.assertRaises(ValueError):
            layer(torch.zeros(256))                                                    # CPU tensor
        with self.assertRaises(ValueError):
            layer(torch.zeros(256, dtype=torch.int32, device="cuda:0"))
        with self.assertRaises(ValueError):
            self.m.Q5KLinear(layer.buf, chunk_elements=10)


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if not res.wasSuccessful():
        print("ATLAS-345 FAIL")
        return 1
    if not HAS_CUDA or res.skipped:
        print(f"ATLAS-345 SKIPPED ({len(res.skipped)} skipped): not a pass")
        return 1
    print(f"ATLAS-345 PASS ({res.testsRun} tests)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
