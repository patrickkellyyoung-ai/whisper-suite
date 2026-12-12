"""ATLAS-351: GPU-resident Q5_0 / Q5_1 / Q8_0 packed linear layers, compared with the CPU reference on cuda:0.

CPU reference = ggml's own C ``dequantize_row_q5_0 / q5_1 / q8_0`` (ggml-base.dll from the local llama.cpp engine)
plus a float64 NumPy matmul.  Inputs: random valid blocks for all three types, and real tensors read from GGUF
models on disk (Q8_0 4096x4096; Q5_0 from MoE expert tensors).  No real Q5_1 tensor exists on this machine, so
Q5_1 is covered with synthetic blocks only.  GPU memory is shared: allocations stay small.

Run: python tests/test_cuda_q_legacy.py   (also valid under pytest; prints "ATLAS-351 PASS")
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
MODELS = Path(r"C:\Users\Kelly\Desktop\Projects\Models")
Q8_MODEL, Q8_TENSOR = MODELS / "qwen3.5-9b-ud-q4-k-xl.gguf", "blk.0.ssm_out.weight"    # (4096, 4096) Q8_0
Q5_0_MODELS = [MODELS / "Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf", MODELS / "DeepSeek-Coder-V2-Lite-16b-A2.4B-Instruct-Q4_K_M.gguf"]
BYTES = {"Q5_0": 22, "Q5_1": 24, "Q8_0": 34}
ORACLE = {"Q5_0": "dequantize_row_q5_0", "Q5_1": "dequantize_row_q5_1", "Q8_0": "dequantize_row_q8_0"}
F16_AT = {"Q5_0": [0], "Q5_1": [0, 2], "Q8_0": [0]}   # f16 scale fields inside a block


def _lib():
    os.add_dll_directory(str(ENGINE))
    return ctypes.CDLL(str(ENGINE / "ggml-base.dll"))


def oracle_decode(qtype: str, raw, numel: int) -> np.ndarray:
    fn = getattr(_lib(), ORACLE[qtype])
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    fn.restype = None
    buf = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint8))
    out = np.empty(numel, dtype=np.float32)
    fn(buf.ctypes.data, out.ctypes.data, numel)
    return out


def random_blocks(qtype: str, n: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, size=(n, BYTES[qtype]), dtype=np.uint8)
    for off in F16_AT[qtype]:
        b[:, off:off + 2] = rng.uniform(0.002, 0.05, size=(n, 1)).astype("<f2").view(np.uint8)
    return b.tobytes()


def close(a, b, rtol):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return bool(np.allclose(a, b, rtol=rtol, atol=rtol * float(np.max(np.abs(b)) or 1.0)))


@unittest.skipUnless(HAS_CUDA, "CUDA not available")
class CudaLegacy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from atlas.backends import cuda_q_legacy as m
        cls.m = m
        torch.cuda.synchronize()

    @classmethod
    def tearDownClass(cls):
        torch.cuda.empty_cache()

    def blocks_on_gpu(self, qt, raw, device="cuda:0"):
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, BYTES[qt]).to(device)

    def test_gpu_dequant_matches_ggml_for_all_three_types(self):
        for qt in BYTES:
            raw = random_blocks(qt, 128, seed=len(qt) * 7 + BYTES[qt])
            got = self.m.dequantize(qt, self.blocks_on_gpu(qt, raw)).cpu().numpy().reshape(-1)
            want = oracle_decode(qt, raw, 128 * 32)
            self.assertTrue(close(got, want, 1e-6), (qt, float(np.max(np.abs(got - want)))))
            self.assertGreater(float(np.std(want)), 0.0, qt)

    def test_q5_high_bit_plane_matters(self):
        """Negative control: flipping the 5th-bit plane must change both the GPU result and disagree with the original."""
        for qt, off in (("Q5_0", 2), ("Q5_1", 4)):
            raw = random_blocks(qt, 64, 5)
            arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(64, BYTES[qt])
            arr[:, off:off + 4] ^= 0xFF
            bad = self.m.dequantize(qt, self.blocks_on_gpu(qt, arr.tobytes())).cpu().numpy().reshape(-1)
            self.assertFalse(close(bad, oracle_decode(qt, raw, 64 * 32), 1e-3), qt)

    def test_linear_matches_cpu_reference_within_1e_3_on_cuda0(self):
        out_f, in_f = 96, 256
        for qt in BYTES:
            raw = random_blocks(qt, out_f * in_f // 32, seed=11)
            layer = self.m.QLegacyLinear.from_packed("w", qt, raw, (out_f, in_f), "cuda:0")
            self.assertEqual((layer.qtype, layer.device), (qt, torch.device("cuda:0")))
            x = np.random.default_rng(12).normal(size=(3, in_f)).astype(np.float32)
            got = layer(torch.from_numpy(x).cuda()).cpu().numpy()
            want = x.astype(np.float64) @ oracle_decode(qt, raw, out_f * in_f).astype(np.float64).reshape(out_f, in_f).T
            self.assertEqual(got.shape, (3, out_f))
            self.assertTrue(close(got, want, 1e-3), (qt, float(np.max(np.abs(got - want)))))
            self.assertLess(layer.packed_bytes, out_f * in_f * 4 * (0.31 if qt != "Q8_0" else 0.29))

    def test_real_q8_0_layer_full_stays_packed_and_matches(self):
        from atlas.sources.gguf_source import GgufTensorSource
        torch.cuda.empty_cache()
        with GgufTensorSource(Q8_MODEL, packed_quants=True) as src:
            layer = self.m.QLegacyLinear.from_gguf(src, Q8_TENSOR, "cuda:0")
        self.assertEqual((layer.qtype, layer.out_features, layer.in_features), ("Q8_0", 4096, 4096))
        dense = 4096 * 4096 * 4
        self.assertEqual(layer.packed_bytes, 4096 * 128 * 34)
        x = torch.randn(1, 4096, device="cuda:0")
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(0)
        base = torch.cuda.memory_allocated(0)
        y = layer(x)
        torch.cuda.synchronize()
        self.assertLess(torch.cuda.max_memory_allocated(0) - base, dense * 0.35, "dense matrix was materialized")
        raw = layer.buf.data.cpu().numpy().tobytes()
        w_ref = oracle_decode("Q8_0", raw, 4096 * 4096).astype(np.float64).reshape(4096, 4096)
        self.assertTrue(close(y.cpu().numpy().reshape(-1), w_ref @ x.cpu().numpy().reshape(-1).astype(np.float64), 1e-3))
        del layer, y, x

    def test_real_q5_0_expert_slice_from_disk(self):
        from atlas.sources.gguf_source import GgufTensorSource
        for path in Q5_0_MODELS:
            if not path.exists():
                continue
            with GgufTensorSource(path, packed_quants=True) as src:
                info = next((t for t in src.list_tensors() if t.dtype == "Q5_0"), None)
                if info is None:
                    continue
                layer = self.m.QLegacyLinear.from_gguf(src, info.name, "cuda:0", rows=48)   # first rows of expert 0
                in_f = info.shape[0]
                view = src.read_tensor_view(info.name)
                raw = bytes(view[: 48 * (in_f // 32) * 22]); view.release()
            w_ref = oracle_decode("Q5_0", raw, 48 * in_f).astype(np.float64).reshape(48, in_f)
            self.assertTrue(close(layer.dequantize().cpu().numpy(), w_ref, 1e-6))
            x = np.random.default_rng(13).normal(size=in_f).astype(np.float32)
            self.assertTrue(close(layer(torch.from_numpy(x).cuda()).cpu().numpy(), w_ref @ x.astype(np.float64), 1e-3))
            return
        self.fail("no real Q5_0 tensor found on disk")

    def test_half_precision_inputs_and_batching(self):
        for qt in BYTES:
            raw = random_blocks(qt, 32 * 256 // 32, 14)
            layer = self.m.QLegacyLinear.from_packed("w", qt, raw, (32, 256), "cuda:0")
            x = np.random.default_rng(15).normal(size=(2, 4, 256)).astype(np.float32)
            want = x.astype(np.float64) @ oracle_decode(qt, raw, 32 * 256).astype(np.float64).reshape(32, 256).T
            for dt, rtol in ((torch.float16, 3e-2), (torch.bfloat16, 5e-2)):
                got = layer(torch.from_numpy(x).cuda().to(dt))
                self.assertEqual((got.dtype, tuple(got.shape)), (dt, (2, 4, 32)))
                self.assertTrue(close(got.float().cpu().numpy(), want, rtol), (qt, dt))

    def test_chunking_invariance_determinism_and_second_gpu(self):
        raw = random_blocks("Q8_0", 40 * 256 // 32, 16)
        x = torch.randn(4, 256, device="cuda:0")
        a = self.m.QLegacyLinear.from_packed("w", "Q8_0", raw, (40, 256), "cuda:0")
        b = self.m.QLegacyLinear.from_packed("w", "Q8_0", raw, (40, 256), "cuda:0", chunk_elements=256)
        self.assertEqual(b.rows_per_chunk, 1)
        self.assertTrue(np.allclose(a(x).cpu().numpy(), b(x).cpu().numpy(), rtol=1e-4, atol=1e-4))
        self.assertTrue(torch.equal(a(x), a(x)))
        if torch.cuda.device_count() > 1:
            c = self.m.QLegacyLinear.from_packed("w", "Q8_0", raw, (40, 256), "cuda:1")
            self.assertEqual(c.device, torch.device("cuda:1"))
            self.assertTrue(np.allclose(c(x.to("cuda:1")).cpu().numpy(), a(x).cpu().numpy(), rtol=1e-4, atol=1e-4))

    def test_validation_errors(self):
        from atlas.backends.cuda_quant_buffer import CudaQuantBuffer
        from atlas.errors import InvalidModelError
        raw = random_blocks("Q5_0", 8, 17)
        with self.assertRaises(InvalidModelError):
            self.m.QLegacyLinear.from_packed("w", "Q5_0", raw[:-1], (1, 256), "cuda:0")
        with self.assertRaises(InvalidModelError):
            self.m.QLegacyLinear.from_packed("w", "Q5_0", raw, (1, 250), "cuda:0")
        with self.assertRaises(InvalidModelError):
            self.m.QLegacyLinear.from_packed("w", "Q4_K", raw, (1, 256), "cuda:0")           # not a legacy type
        with self.assertRaises(InvalidModelError):
            self.m.QLegacyLinear(CudaQuantBuffer.from_packed_bytes("w", "Q5_0", (256,), raw, "cuda:0"))   # 1-D
        with self.assertRaises(InvalidModelError):
            self.m.dequantize("Q8_0", torch.zeros(2, 22, dtype=torch.uint8))                  # wrong block width
        layer = self.m.QLegacyLinear.from_packed("w", "Q5_0", raw, (1, 256), "cuda:0")
        with self.assertRaises(ValueError):
            layer(torch.zeros(255, device="cuda:0"))
        with self.assertRaises(ValueError):
            layer(torch.zeros(256))
        with self.assertRaises(ValueError):
            layer(torch.zeros(256, dtype=torch.int64, device="cuda:0"))
        with self.assertRaises(ValueError):
            self.m.QLegacyLinear(layer.buf, chunk_elements=8)


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if not res.wasSuccessful():
        print("ATLAS-351 FAIL")
        return 1
    if not HAS_CUDA or res.skipped:
        print(f"ATLAS-351 SKIPPED ({len(res.skipped)} skipped): not a pass")
        return 1
    print(f"ATLAS-351 PASS ({res.testsRun} tests)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
