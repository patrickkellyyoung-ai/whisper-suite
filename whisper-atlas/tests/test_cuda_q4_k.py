"""ATLAS-344: CUDA Q4_K on-the-fly dequantization and batched linear projection.

Acceptance: "matches CPU Q4_K reference within 1e-3 on cuda:0."

Checked against TWO independent CPU references - ATLAS's numpy ``k_quants`` and llama.cpp's own
``gguf.quants.dequantize`` (vendored gguf-py) - on random/adversarial blocks AND on real Q4_K tensors read
straight out of production GGUFs. Linear projections are compared with a float64 CPU matmul of the reference
weights. Tolerances: float32/float16 <= 1e-3 (the ticket bound; measured error is far smaller); bfloat16 is
limited by its 8-bit mantissa, so it is held to 2**-8 of the output scale instead and reported as such.

Also proved: weights stay packed in VRAM (4.5 bits/weight), the projection never materializes the full
dequantized matrix (peak extra memory ~ one row chunk), chunking does not change results, memory returns to
baseline when the weights are dropped, and bad inputs are rejected cleanly. Negative controls show the
comparison catches a deliberately wrong dequantizer.

Run:  python tests/test_cuda_q4_k.py   -> "ATLAS-344 PASS"   (or: python -m pytest tests/test_cuda_q4_k.py)
"""
from __future__ import annotations

import gc
import sys
import unittest
import warnings
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
PROJECTS = WS.parent
GGUF_PY = PROJECTS / "WhisperAgentPure" / "app" / "src" / "main" / "cpp" / "llama.cpp" / "gguf-py"
for p in (str(WS), str(GGUF_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from atlas.backends.cuda_q4_k import BLOCK_BYTES, QK_K, Q4KError, Q4KWeights, dequantize_q4_k_blocks, q4_k_linear  # noqa: E402
from atlas.quant import k_quants  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

try:
    from gguf import GGMLQuantizationType as RefQ  # noqa: E402
    from gguf.quants import dequantize as ref_dequantize  # noqa: E402
    HAVE_REF = True
except Exception:  # pragma: no cover
    HAVE_REF = False

CUDA = torch.cuda.is_available() and torch.cuda.device_count() > 0
REAL_MODELS = [PROJECTS / "Models" / "qwen3.5-9b-ud-q4-k-xl.gguf", PROJECTS / "Models" / "Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf"]
TOL = {torch.float32: 1e-3, torch.float16: 1e-3}


def free_mb(dev: int) -> float:
    return torch.cuda.mem_get_info(dev)[0] / 2**20


def roomy_device() -> int:
    return max(range(torch.cuda.device_count()), key=free_mb)


def make_blocks(n: int, seed: int, d_lo: float = 1e-4, d_hi: float = 1e-3) -> np.ndarray:
    """Random Q4_K blocks with VALID (finite, realistic) fp16 d/dmin; every other byte is random."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, size=(n, BLOCK_BYTES), dtype=np.uint8)
    b[:, 0:4] = rng.uniform(d_lo, d_hi, size=(n, 2)).astype(np.float16).view(np.uint8).reshape(n, 4)
    return b


def set_f16(b: np.ndarray, d: float, dmin: float) -> np.ndarray:
    b = b.copy()
    b[:, 0:2] = np.array([d], dtype=np.float16).view(np.uint8)
    b[:, 2:4] = np.array([dmin], dtype=np.float16).view(np.uint8)
    return b


def cpu_ref(blocks: np.ndarray) -> np.ndarray:
    return k_quants.dequantize(blocks, "Q4_K").reshape(-1, QK_K)


def llama_ref(blocks: np.ndarray) -> np.ndarray:
    return ref_dequantize(blocks, RefQ.Q4_K).reshape(-1, QK_K)


def weights_from_blocks(blocks: np.ndarray, in_f: int, out_f: int, dev) -> Q4KWeights:
    return Q4KWeights.from_packed(blocks.tobytes(), in_f, out_f, dev)


def safe_close(src: GgufTensorSource) -> None:
    """Close the source without letting a BufferError from views left alive by a FAILED assertion mask that failure."""
    gc.collect()
    try:
        src.close()
    except BufferError:
        pass


def tolerance(dtype: torch.dtype, ref: np.ndarray) -> float:
    if dtype == torch.bfloat16:
        return 2.0 ** -8 * max(float(np.abs(ref).max()), 1e-12)
    return TOL[dtype]


@unittest.skipUnless(CUDA, "no CUDA device")
class DequantMatchesReferences(unittest.TestCase):
    dev = "cuda:0"

    def test_random_blocks_match_cpu_reference_exactly_in_fp32(self) -> None:
        blocks = make_blocks(4096, seed=1)
        got = dequantize_q4_k_blocks(torch.from_numpy(blocks).to(self.dev), torch.float32).cpu().numpy()
        self.assertEqual(got.shape, (4096, QK_K))
        self.assertLessEqual(float(np.abs(got - cpu_ref(blocks)).max()), 1e-6)

    @unittest.skipUnless(HAVE_REF, "gguf-py reference unavailable")
    def test_random_blocks_match_llama_cpp_reference(self) -> None:
        blocks = make_blocks(4096, seed=2, d_lo=1e-3, d_hi=5e-2)
        got = dequantize_q4_k_blocks(torch.from_numpy(blocks).to(self.dev), torch.float32).cpu().numpy()
        self.assertLessEqual(float(np.abs(got - llama_ref(blocks)).max()), 1e-5)

    def test_adversarial_blocks_fp32(self) -> None:
        base = make_blocks(256, seed=3)
        cases = {
            "all zero bytes": np.zeros((256, BLOCK_BYTES), dtype=np.uint8),
            "all 0xFF payload, d=dmin=1.0": set_f16(np.full((256, BLOCK_BYTES), 255, dtype=np.uint8), 1.0, 1.0),
            "fp16 max d (65504)": set_f16(base, 65504.0, 65504.0),
            "d = 0, dmin = 0.5": set_f16(base, 0.0, 0.5),
            "negative d and dmin": set_f16(base, -0.25, -0.125),
            "fp16 subnormal d": set_f16(base, 6e-8, 6e-8),
        }
        for label, blocks in cases.items():
            with self.subTest(case=label):
                got = dequantize_q4_k_blocks(torch.from_numpy(blocks).to(self.dev), torch.float32).cpu().numpy()
                ref = cpu_ref(blocks)
                self.assertTrue(np.isfinite(got).all())
                scale = max(float(np.abs(ref).max()), 1.0)
                self.assertLessEqual(float(np.abs(got - ref).max()), 1e-6 * scale)

    def test_output_dtypes_within_tolerance(self) -> None:
        blocks = make_blocks(2048, seed=4)
        ref = cpu_ref(blocks)
        self.assertLess(float(np.abs(ref).max()), 1.5, "test data should look like weights (|w| < ~1)")
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                out = dequantize_q4_k_blocks(torch.from_numpy(blocks).to(self.dev), dtype)
                self.assertEqual(out.dtype, dtype)
                self.assertEqual(out.device, torch.device(self.dev))
                err = float(np.abs(out.float().cpu().numpy() - ref).max())
                self.assertLessEqual(err, tolerance(dtype, ref), f"{dtype}: max err {err}")

    def test_negative_control_comparison_detects_a_wrong_dequantizer(self) -> None:
        blocks = make_blocks(512, seed=5)
        t = torch.from_numpy(blocks).to(self.dev)
        d = t[:, 0:2].contiguous().view(torch.float16).float()
        sc = (t[:, 4:8].to(torch.int32) & 63)  # wrong: ignores the packed upper sub-blocks and all mins
        qs = t[:, 16:144].reshape(-1, 4, 32).to(torch.int32)
        wrong = torch.stack([d[:, :, None] * sc[:, 0:4, None].float() * (qs & 0xF).float(),
                             d[:, :, None] * sc[:, 0:4, None].float() * (qs >> 4).float()], dim=2).reshape(-1, QK_K).cpu().numpy()
        self.assertGreater(float(np.abs(wrong - cpu_ref(blocks)).max()), 10 * TOL[torch.float16])
        # swapped nibble order is also caught
        good = dequantize_q4_k_blocks(t, torch.float32).reshape(-1, 2, 32)
        swapped = good.flip(1).reshape(-1, QK_K).cpu().numpy()
        self.assertGreater(float(np.abs(swapped - cpu_ref(blocks)).max()), 1e-3)

    def test_invalid_blocks_rejected(self) -> None:
        z = torch.zeros((4, BLOCK_BYTES), dtype=torch.uint8, device=self.dev)
        for bad in (z.float(), z[:, :100], z.reshape(-1), z.cpu().to(torch.int8)):
            with self.assertRaises(Q4KError):
                dequantize_q4_k_blocks(bad)
        with self.assertRaises(Q4KError):
            dequantize_q4_k_blocks(z, torch.int32)
        self.assertEqual(dequantize_q4_k_blocks(z[:0], torch.float16).shape, (0, QK_K))


@unittest.skipUnless(CUDA, "no CUDA device")
class RealQ4KTensors(unittest.TestCase):
    dev = "cuda:0"

    def setUp(self) -> None:
        self.paths = [p for p in REAL_MODELS if p.is_file()]
        if not self.paths:
            self.skipTest("no real Q4_K GGUF on this machine")

    def _pick(self, src: GgufTensorSource):
        cands = [t for t in src.list_tensors() if t.dtype == "Q4_K" and len(t.shape) == 2 and t.shape[0] % QK_K == 0 and t.shape[0] <= 8192 and t.shape[1] >= 64]
        self.assertTrue(cands, "model has no usable Q4_K tensor")
        return cands[len(cands) // 2]

    def test_real_tensor_dequant_and_projection_match_references(self) -> None:
        checked = []
        for path in self.paths:
            src = GgufTensorSource(path, packed_quants=True)
            try:
                t = self._pick(src)
                in_f, rows = t.shape[0], min(1024, t.shape[1])
                w = Q4KWeights.from_gguf(src, t.name, (0, rows), self.dev)
                self.assertEqual((w.in_features, w.out_features), (in_f, rows))
                row_bytes = in_f // QK_K * BLOCK_BYTES
                raw = np.frombuffer(src.read_tensor_view(t.name)[:rows * row_bytes], dtype=np.uint8)
                blocks = raw.reshape(-1, BLOCK_BYTES)
                ref = cpu_ref(blocks).reshape(rows, in_f)
                got = w.dequantize(torch.float32).cpu().numpy()
                self.assertLessEqual(float(np.abs(got - ref).max()), 1e-6, f"{t.name}: vs numpy reference")
                if HAVE_REF:
                    self.assertLessEqual(float(np.abs(got - llama_ref(blocks).reshape(rows, in_f)).max()), 1e-5, f"{t.name}: vs llama.cpp")
                self.assertTrue(np.isfinite(got).all() and got.std() > 0)
                ref64 = ref.astype(np.float64)
                for batch in (1, 4, 33):
                    for dtype in (torch.float32, torch.float16, torch.bfloat16):
                        g = torch.Generator(device="cpu").manual_seed(batch)
                        x = torch.randn(batch, in_f, generator=g).to(dtype).to(self.dev)
                        y = w.linear(x)
                        self.assertEqual((y.shape, y.dtype), ((batch, rows), dtype))
                        x64 = x.float().cpu().numpy().astype(np.float64)                       # same rounded inputs
                        y_ref = x64 @ ref64.T                                                   # float64 math on reference weights
                        scale = max(1.0, float(np.abs(y_ref).max()))
                        diff = np.abs(y.float().cpu().numpy() - y_ref)
                        err = float(diff.max())
                        if dtype in TOL:                                                         # ticket bound: <= 1e-3
                            self.assertLessEqual(err, TOL[dtype] * scale, f"{path.name}:{t.name} batch={batch} {dtype}: err {err:.3g}")
                        # rigorous first-order forward-error bound for rounding the weights and the output to `dtype`
                        # plus K-term fp32 accumulation: |err_i| <= (2u + K*2^-24) * (|x| |W|^T)_i
                        u = {torch.float32: 2.0 ** -24, torch.float16: 2.0 ** -11, torch.bfloat16: 2.0 ** -8}[dtype]
                        bound = (2 * u + in_f * 2.0 ** -24) * (np.abs(x64) @ np.abs(ref64).T) + 1e-9
                        self.assertTrue(bool((diff <= bound).all()), f"{path.name}:{t.name} batch={batch} {dtype}: exceeds rounding-error bound by {float((diff - bound).max()):.3g}")
                        checked.append((dtype, err / scale))
                del raw, blocks, w
                gc.collect()
            finally:
                safe_close(src)
        worst = {str(d): max(e for dd, e in checked if dd == d) for d in (torch.float32, torch.float16, torch.bfloat16)}
        print(f"     real Q4_K projections OK; worst error relative to output scale: " + ", ".join(f"{k.split('.')[-1]}={v:.2e}" for k, v in worst.items()))

    def test_row_slices_equal_the_corresponding_rows_of_the_whole(self) -> None:
        src = GgufTensorSource(self.paths[0], packed_quants=True)
        try:
            t = self._pick(src)
            whole = Q4KWeights.from_gguf(src, t.name, (0, 64), self.dev)
            part = Q4KWeights.from_gguf(src, t.name, (10, 20), self.dev)
            self.assertTrue(torch.equal(part.dequantize(torch.float32), whole.dequantize(torch.float32)[10:20]))
            self.assertTrue(torch.equal(whole.dequantize(torch.float16, (10, 20)), part.dequantize(torch.float16)))
        finally:
            safe_close(src)


@unittest.skipUnless(CUDA, "no CUDA device")
class ProjectionBehaviour(unittest.TestCase):
    dev = "cuda:0"

    def _w(self, in_f=1024, out_f=300, seed=7, dev=None):
        blocks = make_blocks(out_f * (in_f // QK_K), seed)
        return weights_from_blocks(blocks, in_f, out_f, dev or self.dev), blocks

    def test_chunking_does_not_change_results(self) -> None:
        w, blocks = self._w()
        x = torch.randn(5, w.in_features, device=self.dev)
        base = w.linear(x, chunk_rows=w.out_features)
        for chunk in (1, 7, 64, 299, 300, 10_000):
            with self.subTest(chunk=chunk):
                self.assertLessEqual(float((w.linear(x, chunk_rows=chunk) - base).abs().max()), 1e-4)

    def test_linear_is_deterministic_and_supports_leading_dims_and_bias(self) -> None:
        w, blocks = self._w()
        x = torch.randn(2, 3, w.in_features, device=self.dev)
        bias = torch.randn(w.out_features, device=self.dev)
        a, b = w.linear(x, bias), w.linear(x, bias)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(a.shape, (2, 3, w.out_features))
        ref = x.reshape(-1, w.in_features).double().cpu().numpy() @ cpu_ref(blocks).reshape(w.out_features, -1).astype(np.float64).T + bias.double().cpu().numpy()
        self.assertLessEqual(float(np.abs(a.reshape(-1, w.out_features).cpu().numpy() - ref).max()), 1e-3 * max(1.0, float(np.abs(ref).max())))

    def test_packed_weights_stay_packed_and_memory_returns_to_baseline(self) -> None:
        torch.cuda.synchronize(self.dev)
        w, _ = self._w(in_f=2048, out_f=512)           # warm-up allocations (cuBLAS workspace etc.)
        w.linear(torch.randn(2, 2048, device=self.dev))
        del w
        gc.collect()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated(self.dev)
        w, _ = self._w(in_f=2048, out_f=512)
        resident = torch.cuda.memory_allocated(self.dev) - base
        self.assertEqual(w.packed.dtype, torch.uint8)
        self.assertEqual(w.nbytes_packed, 512 * 2048 // QK_K * BLOCK_BYTES)
        self.assertEqual(w.nbytes_packed * 8 / (512 * 2048), 4.5)           # 4.5 bits per weight
        self.assertTrue(w.nbytes_packed <= resident <= w.nbytes_packed + 4096, f"resident {resident} vs packed {w.nbytes_packed}")
        self.assertLess(resident, 512 * 2048 * 2 * 0.3)                      # < 30% of the fp16 matrix
        w.linear(torch.randn(3, 2048, device=self.dev))
        del w
        gc.collect()
        self.assertEqual(torch.cuda.memory_allocated(self.dev), base, "GPU memory not returned after dropping the weights")

    def test_projection_never_materializes_the_full_weight(self) -> None:
        dev = roomy_device()
        if free_mb(dev) < 450:
            self.skipTest(f"only {free_mb(dev):.0f} MB free on the roomiest GPU")
        in_f, out_f = 4096, 16384
        full_fp16 = in_f * out_f * 2                                          # 128 MiB
        w, _ = self._w(in_f, out_f, seed=9, dev=f"cuda:{dev}")
        x = torch.randn(8, in_f, device=f"cuda:{dev}", dtype=torch.float16)
        w.linear(x, chunk_rows=128)                                           # warm-up
        torch.cuda.synchronize(dev)
        before = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        y = w.linear(x, chunk_rows=128)
        torch.cuda.synchronize(dev)
        extra = torch.cuda.max_memory_allocated(dev) - before
        self.assertLess(extra, 0.25 * full_fp16, f"peak extra {extra / 2**20:.0f} MiB is not << full matrix {full_fp16 / 2**20:.0f} MiB")
        self.assertEqual(tuple(y.shape), (8, out_f))
        # control: materializing the whole matrix does need >= the full fp16 size
        del y
        torch.cuda.reset_peak_memory_stats(dev)
        base2 = torch.cuda.memory_allocated(dev)
        full = w.dequantize(torch.float16)
        torch.cuda.synchronize(dev)
        self.assertGreaterEqual(torch.cuda.max_memory_allocated(dev) - base2, full_fp16)
        del full

    def test_second_gpu_gives_identical_results_when_available(self) -> None:
        if torch.cuda.device_count() < 2 or free_mb(1) < 300:
            self.skipTest("second GPU unavailable or too full")
        blocks = make_blocks(256, seed=11)
        a = dequantize_q4_k_blocks(torch.from_numpy(blocks).to("cuda:0"), torch.float32).cpu()
        b = dequantize_q4_k_blocks(torch.from_numpy(blocks).to("cuda:1"), torch.float32).cpu()
        self.assertTrue(torch.equal(a, b))
        w1, _ = self._w(512, 64, seed=12, dev="cuda:1")
        self.assertEqual(w1.device, torch.device("cuda:1"))
        self.assertEqual(w1.linear(torch.randn(2, 512, device="cuda:1")).device, torch.device("cuda:1"))

    def test_invalid_inputs_are_rejected_cleanly(self) -> None:
        w, blocks = self._w(512, 8)
        x = torch.randn(2, 512, device=self.dev)
        bad_calls = {
            "in_features not multiple of 256": lambda: Q4KWeights.from_packed(b"\x00" * 144, 255, 1, self.dev),
            "zero in_features": lambda: Q4KWeights.from_packed(b"", 0, 1, self.dev),
            "wrong byte count": lambda: Q4KWeights.from_packed(blocks.tobytes()[:-1], 512, 8, self.dev),
            "cpu device": lambda: Q4KWeights.from_packed(blocks.tobytes(), 512, 8, "cpu"),
            "non-uint8 tensor": lambda: Q4KWeights.from_packed(torch.zeros(8 * 2 * 144, dtype=torch.float16), 512, 8, self.dev),
            "x wrong feature dim": lambda: w.linear(torch.randn(2, 256, device=self.dev)),
            "x on cpu": lambda: w.linear(torch.randn(2, 512)),
            "x int dtype": lambda: w.linear(torch.zeros(2, 512, dtype=torch.int32, device=self.dev)),
            "bias wrong size": lambda: w.linear(x, torch.zeros(9, device=self.dev)),
            "chunk_rows 0": lambda: q4_k_linear(x, w, None, 0),
            "chunk_rows bool": lambda: q4_k_linear(x, w, None, True),
            "row range out of bounds": lambda: w.dequantize(torch.float16, (0, 99)),
        }
        for label, fn in bad_calls.items():
            with self.subTest(case=label):
                with self.assertRaises(Q4KError):
                    fn()
        self.assertEqual(w.linear(torch.randn(0, 512, device=self.dev)).shape, (0, 8))   # empty batch is fine


def main() -> int:
    if not CUDA:
        print("ATLAS-344 SKIP (no CUDA device; nothing was verified)")
        return 2
    suite = unittest.TestSuite()
    for cls in (DequantMatchesReferences, RealQ4KTensors, ProjectionBehaviour):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    ok = result.wasSuccessful() and result.testsRun >= 14
    skipped = [str(t[0]) for t in result.skipped]
    print(f"ATLAS-344 TESTS {'PASS' if ok else 'FAIL'} ({result.testsRun} tests, {len(result.skipped)} skipped {skipped})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
