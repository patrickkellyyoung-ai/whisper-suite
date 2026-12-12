"""ATLAS-339: I-quants wired into the mixed-precision QuantDispatcher.

Truth source: ggml's own C dequantizers (``dequantize_row_*`` exported by the llama.cpp ``ggml-base.dll`` that
ships with the local engine).  Every Python decoder and every dispatched matmul is compared with it, on random
valid blocks AND on slices of real tensors read from the K-quant / IQ4_XS GGUF models on disk.  The acceptance
test runs a mixed IQ4_XS + Q5_K + Q6_K + F32 layer.

Run: python tests/test_iquant_dispatch.py   (also valid under pytest; prints "ATLAS-339 PASS")
"""
from __future__ import annotations

import ctypes
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.errors import InvalidModelError, UnsupportedDtypeError  # noqa: E402
from atlas.quant import iquant_dispatch as iq  # noqa: E402
from atlas.quant.dispatcher import QuantTensor  # noqa: E402
from atlas.quant.iquant_dispatch import BLOCK_LAYOUT, IQuantDispatcher, IQuantUnsupportedError, PackedTensor  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

ENGINE = Path(r"C:\Users\Kelly\Desktop\Projects\HermanBody\evals\engine")
MODELS = Path(r"C:\Users\Kelly\Desktop\Projects\Models")
REAL_FILES = [MODELS / "Devstral-Small-2-24B-Instruct-abliterated.IQ4_XS.gguf",
              MODELS / "whisper-v5-13b-A5B-agentic-q4_k_m.gguf",
              MODELS / "qwen3.5-9b-ud-q4-k-xl.gguf",
              MODELS / "Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf"]

ORACLE_FN = {"Q8_0": "dequantize_row_q8_0", "Q4_K": "dequantize_row_q4_K", "Q5_K": "dequantize_row_q5_K",
             "Q6_K": "dequantize_row_q6_K", "IQ4_NL": "dequantize_row_iq4_nl", "IQ4_XS": "dequantize_row_iq4_xs"}
# byte offsets of the f16 scale fields inside one block (set to finite values in synthetic blocks)
F16_FIELDS = {"Q8_0": [0], "Q4_K": [0, 2], "Q5_K": [0, 2], "Q6_K": [208], "IQ4_NL": [0], "IQ4_XS": [0]}
DECODED = tuple(ORACLE_FN)


def _load_oracle():
    os.add_dll_directory(str(ENGINE))
    return ctypes.CDLL(str(ENGINE / "ggml-base.dll"))


LIB = _load_oracle()


def oracle_decode(qtype: str, raw, numel: int) -> np.ndarray:
    """Reference decode by ggml's C code."""
    fn = getattr(LIB, ORACLE_FN[qtype])
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    fn.restype = None
    buf = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint8))
    out = np.empty(numel, dtype=np.float32)
    fn(buf.ctypes.data, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), numel)
    return out


def random_blocks(qtype: str, n_blocks: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    block, size = BLOCK_LAYOUT[qtype]
    b = rng.integers(0, 256, size=(n_blocks, size), dtype=np.uint8)
    for off in F16_FIELDS[qtype]:
        b[:, off:off + 2] = rng.uniform(0.002, 0.05, size=(n_blocks, 1)).astype("<f2").view(np.uint8)
    return b.tobytes()


def close(a, b, rtol=1e-5):
    scale = float(np.max(np.abs(b))) or 1.0
    return np.allclose(a, b, rtol=rtol, atol=1e-6 * scale)


class Decoders(unittest.TestCase):
    def test_every_decoder_matches_ggml_on_random_blocks(self):
        for qt in DECODED:
            block, size = BLOCK_LAYOUT[qt]
            numel = block * 40
            raw = random_blocks(qt, 40, seed=hash(qt) & 0xFFFF)
            got = iq.DEFAULT_DECODERS[qt](raw, numel)
            want = oracle_decode(qt, raw, numel)
            self.assertEqual(got.shape, want.shape, qt)
            self.assertTrue(close(got, want, 1e-6), f"{qt}: max diff {np.max(np.abs(got - want))}")
            self.assertGreater(float(np.std(want)), 0.0, f"{qt}: oracle output is constant: vacuous test")

    def test_negative_control_the_oracle_catches_a_wrong_decoder(self):
        raw = random_blocks("Q4_K", 8, 1)
        good = iq.decode_q4_k(raw, 8 * 256)
        # swap the low/high nibble roles: a classic bug.  The comparison must flag it.
        swapped = np.frombuffer(raw, dtype=np.uint8).copy().reshape(8, 144)
        swapped[:, 16:] = ((swapped[:, 16:] & 0xF) << 4) | (swapped[:, 16:] >> 4)
        bad = iq.decode_q4_k(swapped.tobytes(), 8 * 256)
        want = oracle_decode("Q4_K", raw, 8 * 256)
        self.assertTrue(close(good, want, 1e-6))
        self.assertFalse(close(bad, want, 1e-6))

    def test_float_decoders(self):
        a = np.array([1.5, -2.25, 3.0e-3, 100.0], dtype=np.float32)
        self.assertTrue(np.array_equal(iq.DEFAULT_DECODERS["F32"](a.tobytes(), 4), a))
        h = a.astype("<f2")
        self.assertTrue(np.array_equal(iq.DEFAULT_DECODERS["F16"](h.tobytes(), 4), h.astype(np.float32)))
        bf = (a.view(np.uint32) >> 16).astype("<u2")  # truncating f32 -> bf16
        self.assertTrue(np.array_equal(iq.DEFAULT_DECODERS["BF16"](bf.tobytes(), 4),
                                       (bf.astype(np.uint32) << 16).view(np.float32)))


class RealTensors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.found: dict[str, tuple[Path, str]] = {}
        for p in REAL_FILES:
            if not p.exists():
                continue
            with GgufTensorSource(p, packed_quants=True) as src:
                for t in src.list_tensors():
                    if t.dtype in DECODED and len(t.shape) == 2 and t.shape[1] >= 8 and t.dtype not in cls.found:
                        cls.found[t.dtype] = (p, t.name)

    def test_real_models_provide_the_required_quant_types(self):
        for qt in ("Q4_K", "Q6_K", "IQ4_XS"):
            self.assertIn(qt, self.found, f"no real {qt} tensor found on disk among {[p.name for p in REAL_FILES]}")

    def test_real_slices_decode_and_matmul_like_ggml(self):
        checked = []
        for qt, (path, name) in sorted(self.found.items()):
            with GgufTensorSource(path, packed_quants=True) as src:
                full = PackedTensor.from_gguf(src, name)
                part = full.row_slice(0, 6)
                raw = bytes(np.frombuffer(part.raw, dtype=np.uint8))  # copy so the mmap can close
                del part, full
            numel = len(raw) // BLOCK_LAYOUT[qt][1] * BLOCK_LAYOUT[qt][0]
            cols = numel // 6
            w = PackedTensor(f"{name}[0:6]", qt, (6, cols), raw)
            d = IQuantDispatcher()
            self.assertTrue(close(d.dequantize(w).reshape(-1), oracle_decode(qt, raw, numel), 1e-6), qt)
            x = np.random.default_rng(7).normal(size=cols).astype(np.float32)
            want = oracle_decode(qt, raw, numel).astype(np.float64).reshape(6, cols) @ x.astype(np.float64)
            got = d.matmul(x, w)
            self.assertTrue(np.allclose(got, want, rtol=2e-4, atol=1e-4 * float(np.max(np.abs(want)))), (qt, got, want))
            checked.append(qt)
        self.assertTrue({"Q4_K", "Q6_K", "IQ4_XS"} <= set(checked), checked)


class Dispatch(unittest.TestCase):
    def packed(self, qt, out, inn, seed, name=None):
        block, size = BLOCK_LAYOUT[qt]
        raw = random_blocks(qt, out * inn // block, seed)
        return PackedTensor(name or f"w_{qt}", qt, (out, inn), raw), raw

    def test_acceptance_mixed_iq4_xs_q5_k_q6_k_f32_layer_matches_ggml(self):
        d = IQuantDispatcher()
        norm_vals = np.random.default_rng(3).uniform(0.5, 1.5, 512).astype(np.float32)
        norm = PackedTensor("attn_norm", "F32", (512,), norm_vals.tobytes())
        w1, r1 = self.packed("IQ4_XS", 256, 512, 11, "ffn_up")     # 512 -> 256
        w2, r2 = self.packed("Q5_K", 256, 256, 12, "ffn_gate")     # 256 -> 256
        w3, r3 = self.packed("Q6_K", 128, 256, 13, "ffn_down")     # 256 -> 128
        head_vals = np.random.default_rng(4).normal(0, 0.1, (64, 128)).astype(np.float32)
        head = PackedTensor("output", "F32", (64, 128), head_vals.tobytes())  # F32 matmul weight
        x = np.random.default_rng(5).normal(size=512).astype(np.float32)

        got = d.mixed_layer(x, norm, [w1, w2, w3, head])

        xv = x.astype(np.float64)
        h = xv / np.sqrt(np.mean(xv * xv) + 1e-5) * norm_vals
        for qt, raw, (o, i) in (("IQ4_XS", r1, (256, 512)), ("Q5_K", r2, (256, 256)), ("Q6_K", r3, (128, 256))):
            h = oracle_decode(qt, raw, o * i).astype(np.float64).reshape(o, i) @ h
        want = head_vals.astype(np.float64) @ h
        self.assertEqual(got.shape, (64,))
        self.assertTrue(np.allclose(got, want, rtol=5e-4, atol=1e-4 * float(np.max(np.abs(want)))),
                        f"max diff {np.max(np.abs(got - want))}")
        self.assertEqual(d.dispatch_counts, {"F32": 2, "IQ4_XS": 1, "Q5_K": 1, "Q6_K": 1})

    def test_batched_input_and_chunked_decode_agree_with_one_shot(self):
        w, raw = self.packed("IQ4_XS", 96, 512, 21)
        x = np.random.default_rng(1).normal(size=(5, 512)).astype(np.float32)
        a = IQuantDispatcher().matmul(x, w)
        small = IQuantDispatcher(); small.CHUNK_ELEMENTS = 512 * 7   # forces 7-row chunks
        b = small.matmul(x, w)
        want = x.astype(np.float64) @ oracle_decode("IQ4_XS", raw, 96 * 512).astype(np.float64).reshape(96, 512).T
        self.assertEqual(a.shape, (5, 96))
        self.assertTrue(np.allclose(a, b, rtol=1e-5, atol=1e-6 * float(np.max(np.abs(a)))))  # BLAS order may differ in the last bit
        self.assertTrue(np.allclose(a, want, rtol=2e-4, atol=1e-4 * float(np.max(np.abs(want)))))

    def test_unimplemented_iquants_are_registered_but_refuse_loudly(self):
        d = IQuantDispatcher()
        status = d.iquant_status()
        self.assertEqual(set(status), set(iq.I_QUANT_TYPES))
        self.assertEqual(status["IQ4_XS"], "live")
        self.assertEqual(status["IQ4_NL"], "live")
        for qt in ("IQ3_S", "IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M"):
            self.assertTrue(status[qt].startswith("pending"), qt)
            block, size = BLOCK_LAYOUT[qt]
            w = PackedTensor(f"t_{qt}", qt, (2, block), bytes(2 * size))
            with self.assertRaises(IQuantUnsupportedError) as cm:
                d.matmul(np.zeros(block, np.float32), w)
            self.assertEqual(cm.exception.code, "UNSUPPORTED_DTYPE")
            self.assertIn(qt, str(cm.exception))
            self.assertIsInstance(cm.exception, UnsupportedDtypeError)
        self.assertEqual(d.dispatch_counts, {})   # refused calls are not counted as dispatched

    def test_register_decoder_makes_a_pending_type_live(self):
        d = IQuantDispatcher()
        w = PackedTensor("t", "IQ3_S", (2, 256), bytes(2 * 110))
        calls = []

        def dec(raw, numel):
            calls.append(numel)
            return np.full(numel, 0.5, dtype=np.float32)   # test double for the registration hook only
        d.register_decoder("iq3_s", dec)
        self.assertEqual(d.iquant_status()["IQ3_S"], "live")
        out = d.matmul(np.ones(256, np.float32), w)
        self.assertTrue(np.allclose(out, [128.0, 128.0]))
        self.assertEqual(calls, [512])
        with self.assertRaises(ValueError):
            d.register_decoder("IQ9_Z", dec)

    def test_parent_float_quant_tensor_path_is_unchanged(self):
        d = IQuantDispatcher()
        x = [1.0, 2.0, 3.0, 4.0]
        norm = QuantTensor("n", "F32", (1, 4), [1.0] * 4)
        q = QuantTensor("q", "Q4_K", (4, 4), [1.0 if i == j else 0.0 for i in range(4) for j in range(4)], 0.5)
        dn = QuantTensor("d", "Q6_K", (2, 4), [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0], 0.25)
        out = d.dispatch_mixed_layer(x, norm, q, dn)
        self.assertEqual(len(out), 2)
        self.assertEqual(d.dispatch_counts, {"F32": 1, "Q4_K": 1, "Q6_K": 1})
        with self.assertRaises(ValueError):
            d.matmul(x, QuantTensor("u", "IQ4_XS", (1, 4), [0.0] * 4))   # float path has no IQ4_XS route

    def test_validation_errors(self):
        d = IQuantDispatcher()
        w, _ = self.packed("Q6_K", 4, 256, 5)
        with self.assertRaises(ValueError):
            d.matmul(np.zeros(255, np.float32), w)                       # wrong input dim
        with self.assertRaises(InvalidModelError):
            PackedTensor("bad", "Q6_K", (4, 256), bytes(10))              # wrong byte count
        with self.assertRaises(InvalidModelError):
            PackedTensor("bad", "Q6_K", (4, 100), bytes(10))              # row not whole blocks
        with self.assertRaises(InvalidModelError):
            PackedTensor("bad", "Q9_9", (4, 256), bytes(10))              # unknown type
        v = PackedTensor("vec", "F32", (8,), np.zeros(8, np.float32).tobytes())
        with self.assertRaises(ValueError):
            d.matmul(np.zeros(8, np.float32), v)                          # matmul needs 2-D
        with self.assertRaises(ValueError):
            d.rms_norm(np.zeros(256, np.float32), w)                      # quantized norm weight rejected
        with self.assertRaises(ValueError):
            w.row_slice(3, 9)

    def test_row_slice_shares_memory_and_matches(self):
        w, raw = self.packed("Q5_K", 8, 256, 31)
        s = w.row_slice(2, 5)
        self.assertEqual(s.shape, (3, 256))
        self.assertTrue(np.shares_memory(np.frombuffer(s.raw, np.uint8), np.frombuffer(raw, np.uint8)))
        full = oracle_decode("Q5_K", raw, 8 * 256).reshape(8, 256)
        self.assertTrue(close(IQuantDispatcher().dequantize(s), full[2:5], 1e-6))


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if res.wasSuccessful() and not res.skipped:
        print(f"ATLAS-339 PASS ({res.testsRun} tests)")
        return 0
    print("ATLAS-339 FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
