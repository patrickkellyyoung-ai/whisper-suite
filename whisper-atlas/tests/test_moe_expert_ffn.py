"""Tests for atlas/moe/expert_ffn.py (ATLAS-364).

    python tests/test_moe_expert_ffn.py   ->  ATLAS_364_EXPERT_FFN PASS
(also runs under ``pytest tests/test_moe_expert_ffn.py``).
"""
import contextlib
import dataclasses
import importlib.util
import io
import math
import struct
import sys
import tempfile
import tracemalloc
import unittest
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "atlas").is_dir():  # copied by the mutation harness
    ROOT = Path.home() / "Desktop" / "Projects" / "whisper_atlas"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SIBLING = Path(__file__).resolve().parent / "expert_ffn.py"
if _SIBLING.is_file():  # mutation harness: exercise the mutated sibling under its real dotted name
    import atlas.moe  # noqa: F401

    _spec = importlib.util.spec_from_file_location("atlas.moe.expert_ffn", str(_SIBLING))
    F = importlib.util.module_from_spec(_spec)
    sys.modules["atlas.moe.expert_ffn"] = F
    _spec.loader.exec_module(F)
else:
    from atlas.moe import expert_ffn as F
from atlas.moe.expert_slice import ExpertSlicer  # noqa: E402
from atlas.quant import k_quants  # noqa: E402
from atlas.quant.ggml_types import get_type  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

F32 = np.float32
TOL = 1e-3  # the ticket's acceptance tolerance vs the dense reference

# f16 field positions (byte offset -> kind) per block type, used to keep random blocks finite.
SCALE_FIELDS = {"Q4_0": (0,), "Q4_1": (0, 2), "Q5_0": (0,), "Q5_1": (0, 2), "Q8_0": (0,),
                "Q2_K": (80, 82), "Q3_K": (108,), "Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,)}
# Calibrated so each type\u0027s FFN output is O(1): float32 cannot honour an absolute 1e-3 on outputs of 1e4.
SCALE_RANGE = {"Q4_0": 0.04, "Q4_1": 0.01, "Q5_0": 0.02, "Q5_1": 0.0035, "Q8_0": 0.002, "Q2_K": 0.0045,
               "Q3_K": 0.0018, "Q4_K": 0.00014, "Q5_K": 0.000045, "Q6_K": 0.00006}
BLOCK = {"Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24), "Q8_0": (32, 34),
         "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210)}


def random_packed(rng, qtype, rows, cols):
    """(bytes, kind) for a random but finite packed ``[rows, cols]`` matrix of ``qtype``."""
    if qtype == "F32":
        return (rng.standard_normal((rows, cols)) * 0.1).astype(F32).tobytes()
    if qtype == "F16":
        return (rng.standard_normal((rows, cols)) * 0.1).astype(np.float16).tobytes()
    if qtype == "BF16":
        bits = ((rng.standard_normal((rows, cols)) * 0.1).astype(F32).view(np.uint32) >> 16).astype(np.uint16)
        return bits.tobytes()
    elems, nbytes = BLOCK[qtype]
    blocks = rng.integers(0, 256, size=(rows * (cols // elems), nbytes), dtype=np.uint8)
    for off in SCALE_FIELDS[qtype]:
        vals = rng.uniform(0.2, 1.0, size=len(blocks)) * SCALE_RANGE[qtype]
        if qtype in ("Q4_1", "Q5_1") and off == 2:
            vals = rng.uniform(-1.0, 1.0, size=len(blocks)) * SCALE_RANGE[qtype]
        blocks[:, off:off + 2] = vals.astype(np.float16).view(np.uint8).reshape(-1, 2)
    return blocks.tobytes()


# ------------------------------------------------- independent, spec-literal oracles (python loops)
def oracle_decode(qtype, data, rows, cols):
    """Decode straight from the GGML layouts, one element at a time - shares no code with the module."""
    raw = np.frombuffer(data, dtype=np.uint8)
    if qtype == "F32":
        return raw.view(F32).reshape(rows, cols).astype(np.float64)
    if qtype == "F16":
        return raw.view(np.float16).reshape(rows, cols).astype(np.float64)
    if qtype == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(F32).reshape(rows, cols).astype(np.float64)
    if qtype in ("Q4_0", "Q4_1", "Q5_0", "Q8_0"):
        size = BLOCK[qtype][1]
        out = []
        for b in range(len(raw) // size):
            blk = raw[b * size:(b + 1) * size]
            d = float(np.frombuffer(blk[0:2].tobytes(), dtype=np.float16)[0])
            y = [0.0] * 32
            if qtype == "Q4_0":
                for j in range(16):
                    y[j] = ((int(blk[2 + j]) & 15) - 8) * d
                    y[j + 16] = ((int(blk[2 + j]) >> 4) - 8) * d
            elif qtype == "Q4_1":
                m = float(np.frombuffer(blk[2:4].tobytes(), dtype=np.float16)[0])
                for j in range(16):
                    y[j] = (int(blk[4 + j]) & 15) * d + m
                    y[j + 16] = (int(blk[4 + j]) >> 4) * d + m
            elif qtype == "Q5_0":
                qh = struct.unpack("<I", blk[2:6].tobytes())[0]
                for j in range(16):
                    x0 = ((int(blk[6 + j]) & 15) | (((qh >> j) & 1) << 4)) - 16
                    x1 = ((int(blk[6 + j]) >> 4) | (((qh >> (j + 16)) & 1) << 4)) - 16
                    y[j], y[j + 16] = x0 * d, x1 * d
            else:  # Q8_0
                for j in range(32):
                    y[j] = int(np.int8(blk[2 + j])) * d
            out.extend(y)
        return np.array(out, dtype=np.float64).reshape(rows, cols)
    # Q5_1 and K-quants: the repo's verified bit-exact decoder is the reference
    return k_quants.dequantize(data, qtype).astype(np.float64).reshape(rows, cols)


def silu(x):
    return x / (1.0 + np.exp(-x))


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def dense_ffn(x, wg, wu, wd, act=silu, bg=None, bu=None, bd=None):
    g = x @ wg.T + (0 if bg is None else bg)
    u = x @ wu.T + (0 if bu is None else bu)
    return (act(g) * u) @ wd.T + (0 if bd is None else bd)


def make_ffn(rng, qtype, d, ff, **kw):
    mats = {n: random_packed(rng, qtype, o, i) for n, (o, i) in (("gate", (ff, d)), ("up", (ff, d)), ("down", (d, ff)))}
    shapes = {"gate": (ff, d), "up": (ff, d), "down": (d, ff)}
    weights = {n: F.ExpertWeights.make(mats[n], qtype, *shapes[n]) for n in mats}
    ffn = F.ExpertFFN(weights["gate"], weights["up"], weights["down"], **kw)
    dense = {n: oracle_decode(qtype, mats[n], *shapes[n]) for n in mats}
    return ffn, dense, mats


class DecoderOracleTests(unittest.TestCase):
    def test_decoders_match_spec_literal_oracles(self):
        rng = np.random.default_rng(1)
        for qtype in ("F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q8_0"):
            rows, cols = 3, 64
            data = random_packed(rng, qtype, rows, cols)
            got = F.dequantize_rows(data, qtype, cols, 0, rows).astype(np.float64)
            np.testing.assert_allclose(got, oracle_decode(qtype, data, rows, cols), rtol=1e-6, atol=1e-9, err_msg=qtype)

    def test_row_ranges_select_exactly_those_rows(self):
        rng = np.random.default_rng(2)
        data = random_packed(rng, "Q8_0", 6, 64)
        whole = F.dequantize_rows(data, "Q8_0", 64, 0, 6)
        self.assertEqual(whole.shape, (6, 64))
        for lo, hi in ((0, 1), (2, 5), (5, 6), (0, 6)):
            np.testing.assert_array_equal(F.dequantize_rows(data, "Q8_0", 64, lo, hi), whole[lo:hi])
        self.assertEqual(F.dequantize_rows(data, "Q8_0", 64, 3, 3).shape, (0, 64))

    def test_decoder_edge_values(self):
        # Q4_0 all-zero nibbles decode to -8*d; all-0xFF to +7*d ; Q8_0 -128 is representable
        d = np.float16(2.0).tobytes()
        q4_lo = d + bytes(16)
        np.testing.assert_allclose(F.dequantize_rows(q4_lo, "Q4_0", 32, 0, 1), np.full((1, 32), -16.0))
        q4_hi = d + b"\xff" * 16
        np.testing.assert_allclose(F.dequantize_rows(q4_hi, "Q4_0", 32, 0, 1), np.full((1, 32), 14.0))
        q8 = d + bytes([0x80]) + bytes(31)
        out = F.dequantize_rows(q8, "Q8_0", 32, 0, 1)
        self.assertEqual((out[0, 0], out[0, 1]), (-256.0, 0.0))
        bf = np.array([1.0, -2.5, 3.140625], dtype=F32).view(np.uint32) >> 16
        np.testing.assert_array_equal(F.dequantize_rows(bf.astype(np.uint16).tobytes(), "BF16", 3, 0, 1),
                                      [[1.0, -2.5, 3.140625]])

    def test_range_and_type_errors(self):
        data = random_packed(np.random.default_rng(3), "Q8_0", 2, 32)
        for lo, hi in ((-1, 1), (1, 0), (0, 3)):
            with self.assertRaises(F.ExpertFFNError) as ctx:
                F.dequantize_rows(data, "Q8_0", 32, lo, hi)
            self.assertEqual(ctx.exception.field, "rows")
        with self.assertRaises(F.ExpertFFNError) as ctx:
            F.dequantize_rows(data, "Q8_0", 40, 0, 1)
        self.assertEqual(ctx.exception.field, "in_features")
        for bad in ("IQ4_XS", "Q8_K", "Q8_1"):
            with self.assertRaises(F.ExpertFFNError) as ctx:
                F.dequantize_rows(data, bad, 256, 0, 1)
            self.assertEqual(ctx.exception.field, "ggml_type")
        self.assertEqual(set(F.SUPPORTED_TYPES), {"F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
                                                  "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"})


class DenseParityTests(unittest.TestCase):
    """Acceptance: expert FFN from packed bytes matches the dense FFN within 1e-3, for every dtype."""

    def run_type(self, qtype, d, ff, act="silu", chunk_rows=F.DEFAULT_CHUNK_ROWS):
        rng = np.random.default_rng(zlib.crc32(qtype.encode()))  # stable across processes
        ffn, dense, _ = make_ffn(rng, qtype, d, ff, activation=act, chunk_rows=chunk_rows)
        x = rng.standard_normal((4, d)).astype(F32)
        got = ffn.forward(x)
        ref = dense_ffn(x.astype(np.float64), dense["gate"], dense["up"], dense["down"],
                        silu if act == "silu" else gelu_tanh if act == "gelu_tanh" else (lambda v: np.maximum(v, 0)))
        err = float(np.abs(got - ref).max())
        mag = float(np.abs(ref).max())
        return err, mag, got

    def test_every_supported_type_matches_dense_within_1e_3(self):
        for qtype in F.SUPPORTED_TYPES:
            d, ff = (64, 96) if qtype in ("F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0") else (256, 256)
            with self.subTest(qtype=qtype):
                err, mag, got = self.run_type(qtype, d, ff)
                self.assertEqual(got.dtype, F32)
                self.assertTrue(np.isfinite(got).all(), qtype)
                self.assertTrue(0.01 < mag < 200, f"{qtype}: output scale {mag:.3g} is not a meaningful O(1) test")
                self.assertLessEqual(err, TOL, f"{qtype}: max abs err {err:.3e} (|ref|max={mag:.3g})")

    def test_each_activation_matches_dense(self):
        for act in ("silu", "gelu_tanh", "relu"):
            with self.subTest(act=act):
                err, mag, _ = self.run_type("Q8_0", 64, 96, act=act)
                self.assertGreater(mag, 1e-3)
                self.assertLessEqual(err, TOL)

    def test_f32_experts_reproduce_the_original_float_weights(self):
        rng = np.random.default_rng(7)
        d, ff = 48, 80
        wg, wu, wd = ((rng.standard_normal(s) * 0.1).astype(F32) for s in ((ff, d), (ff, d), (d, ff)))
        ffn = F.ExpertFFN(F.ExpertWeights.make(wg.tobytes(), "F32", ff, d), F.ExpertWeights.make(wu.tobytes(), "F32", ff, d),
                          F.ExpertWeights.make(wd.tobytes(), "F32", d, ff))
        x = rng.standard_normal((5, d)).astype(F32)
        ref = dense_ffn(x.astype(np.float64), wg.astype(np.float64), wu.astype(np.float64), wd.astype(np.float64))
        np.testing.assert_allclose(ffn.forward(x), ref, rtol=1e-4, atol=1e-5)

    def test_q8_0_quantisation_tracks_the_unquantised_model(self):
        rng = np.random.default_rng(8)
        d, ff = 64, 64

        def pack_q8(w):
            blocks = w.reshape(-1, 32)
            scale = np.abs(blocks).max(axis=1, keepdims=True) / 127.0
            q = np.clip(np.rint(blocks / scale), -127, 127).astype(np.int8)
            return b"".join(scale[i].astype(np.float16).tobytes() + q[i].tobytes() for i in range(len(blocks)))

        wg, wu, wd = ((rng.standard_normal(s) * 0.2).astype(F32) for s in ((ff, d), (ff, d), (d, ff)))
        ffn = F.ExpertFFN(*(F.ExpertWeights.make(pack_q8(w), "Q8_0", *w.shape) for w in (wg, wu, wd)))
        x = rng.standard_normal((6, d)).astype(F32)
        ref = dense_ffn(x.astype(np.float64), wg.astype(np.float64), wu.astype(np.float64), wd.astype(np.float64))
        rel = np.abs(ffn.forward(x) - ref).max() / np.abs(ref).max()
        self.assertLess(rel, 0.02, f"Q8_0 should stay within ~1% of the float model, got {rel:.3%}")
        self.assertGreater(rel, 0.0, "a lossy format cannot be bit-identical - decoding is probably bypassed")


class ActivationTests(unittest.TestCase):
    X = np.array([-100.0, -20.0, -3.0, -0.5, 0.0, 0.5, 3.0, 20.0, 100.0], dtype=F32)

    def test_silu(self):
        ref = silu(self.X.astype(np.float64))
        np.testing.assert_allclose(F.ACTIVATIONS["silu"](self.X), ref, rtol=1e-5, atol=1e-6)
        self.assertTrue(np.isfinite(F.ACTIVATIONS["silu"](np.array([-1e4, 1e4], dtype=F32))).all())

    def test_gelu_tanh(self):
        np.testing.assert_allclose(F.ACTIVATIONS["gelu_tanh"](self.X), gelu_tanh(self.X.astype(np.float64)),
                                   rtol=1e-5, atol=1e-5)

    def test_relu(self):
        np.testing.assert_array_equal(F.ACTIVATIONS["relu"](self.X), np.maximum(self.X, 0))

    def test_known_values(self):
        self.assertAlmostEqual(float(F.ACTIVATIONS["silu"](np.array([1.0], dtype=F32))[0]), 0.7310586, places=6)
        self.assertAlmostEqual(float(F.ACTIVATIONS["gelu_tanh"](np.array([1.0], dtype=F32))[0]), 0.8411920, places=5)
        self.assertEqual(set(F.ACTIVATIONS), {"silu", "gelu_tanh", "relu"})


class BiasTests(unittest.TestCase):
    def test_biases_are_applied_to_each_projection(self):
        rng = np.random.default_rng(11)
        d, ff = 32, 32
        mats = {n: (rng.standard_normal(s) * 0.2).astype(F32) for n, s in
                (("g", (ff, d)), ("u", (ff, d)), ("d", (d, ff)))}
        bias = {"g": rng.standard_normal(ff).astype(F32), "u": rng.standard_normal(ff).astype(F32),
                "d": rng.standard_normal(d).astype(F32)}
        mk = lambda n: F.ExpertWeights.make(mats[n].tobytes(), "F32", *mats[n].shape, bias=bias[n])  # noqa: E731
        ffn = F.ExpertFFN(mk("g"), mk("u"), mk("d"))
        x = rng.standard_normal((3, d)).astype(F32)
        f64 = lambda a: a.astype(np.float64)  # noqa: E731
        ref = dense_ffn(f64(x), f64(mats["g"]), f64(mats["u"]), f64(mats["d"]), bg=f64(bias["g"]), bu=f64(bias["u"]),
                        bd=f64(bias["d"]))
        np.testing.assert_allclose(ffn.forward(x), ref, rtol=1e-4, atol=1e-5)
        nobias = F.ExpertFFN(*(F.ExpertWeights.make(mats[n].tobytes(), "F32", *mats[n].shape) for n in "gud"))
        self.assertGreater(np.abs(ffn.forward(x) - nobias.forward(x)).max(), 0.1)

    def test_bad_bias_rejected(self):
        data = np.zeros((4, 4), dtype=F32).tobytes()
        for bad in (np.zeros(3, dtype=F32), np.zeros((4, 1), dtype=F32), np.zeros(5, dtype=F32)):
            with self.assertRaises(F.ExpertFFNError) as ctx:
                F.ExpertWeights.make(data, "F32", 4, 4, bias=bad)
            self.assertEqual(ctx.exception.field, "bias")
        with self.assertRaises(ValueError):
            F.ExpertWeights.make(data, "F32", 4, 4, bias="ab")  # not numeric at all
        # make() coerces numeric biases to float32; the raw constructor is strict about dtype.
        coerced = F.ExpertWeights.make(data, "F32", 4, 4, bias=np.arange(4, dtype=np.int32))
        self.assertEqual((coerced.bias.dtype, coerced.bias.tolist()), (F32, [0.0, 1.0, 2.0, 3.0]))
        with self.assertRaises(F.ExpertFFNError) as ctx:
            F.ExpertWeights(data, get_type("F32"), 4, 4, bias=np.arange(4, dtype=np.int32))
        self.assertEqual(ctx.exception.field, "bias")


class ShapeAndInputTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(21)
        self.ffn, self.dense, _ = make_ffn(self.rng, "Q8_0", 64, 96)

    def test_vector_and_batch_agree(self):
        x = self.rng.standard_normal((5, 64)).astype(F32)
        batch = self.ffn.forward(x)
        self.assertEqual(batch.shape, (5, 64))
        for i in range(5):
            one = self.ffn.forward(x[i])
            self.assertEqual(one.shape, (64,))
            np.testing.assert_allclose(one, batch[i], rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(self.ffn(x), batch)  # __call__ alias

    def test_empty_batch(self):
        out = self.ffn.forward(np.empty((0, 64), dtype=F32))
        self.assertEqual((out.shape, out.dtype), ((0, 64), F32))

    def test_float_dtypes_accepted_and_result_is_float32(self):
        x = self.rng.standard_normal((2, 64))
        base = self.ffn.forward(x.astype(F32))
        for dt in (np.float64, np.float16):
            out = self.ffn.forward(x.astype(dt))
            self.assertEqual(out.dtype, F32)
            np.testing.assert_allclose(out, base, rtol=2e-2, atol=2e-2)

    def test_non_contiguous_input(self):
        x = self.rng.standard_normal((64, 3)).astype(F32).T  # F-ordered view
        self.assertFalse(x.flags["C_CONTIGUOUS"])
        np.testing.assert_allclose(self.ffn.forward(x), self.ffn.forward(np.ascontiguousarray(x)), rtol=1e-6)

    def test_invalid_inputs(self):
        cases = [np.zeros(63, dtype=F32), np.zeros((2, 65), dtype=F32), np.zeros((2, 2, 64), dtype=F32),
                 np.zeros((), dtype=F32), np.zeros(64, dtype=np.int64), np.zeros(64, dtype=bool),
                 np.array(["a"] * 64)]
        for x in cases:
            with self.assertRaises(F.ExpertFFNError) as ctx:
                self.ffn.forward(x)
            self.assertEqual(ctx.exception.field, "x")

    def test_chunking_does_not_change_the_answer(self):
        x = self.rng.standard_normal((3, 64)).astype(F32)
        ref = self.ffn.forward(x)
        for chunk in (1, 7, 64, 96, 10_000):
            other = F.ExpertFFN(self.ffn.gate, self.ffn.up, self.ffn.down, chunk_rows=chunk)
            np.testing.assert_allclose(other.forward(x), ref, rtol=1e-5, atol=1e-6, err_msg=f"chunk={chunk}")

    def test_chunk_rows_validation(self):
        for bad in (0, -1, True, 2.0, "8", None):
            with self.assertRaises(F.ExpertFFNError) as ctx:
                F.ExpertFFN(self.ffn.gate, self.ffn.up, self.ffn.down, chunk_rows=bad)
            self.assertEqual(ctx.exception.field, "chunk_rows")


class MemoryTests(unittest.TestCase):
    def test_a_full_dense_projection_is_never_materialised(self):
        rng = np.random.default_rng(31)
        d, ff = 256, 2048
        ffn, _, _ = make_ffn(rng, "Q8_0", d, ff, chunk_rows=8)
        x = rng.standard_normal((1, d)).astype(F32)
        dense_bytes = ff * d * 4  # one float32 projection = 2 MiB
        ffn.forward(x)  # warm caches/imports
        tracemalloc.start()
        ffn.forward(x)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertLess(peak, dense_bytes // 4, f"peak {peak} B suggests a whole projection ({dense_bytes} B) was decoded")


class ValidationTests(unittest.TestCase):
    def w(self, qtype="F32", out=4, inn=4, data=None):
        gt = get_type(qtype)
        data = data if data is not None else bytes(out * gt.row_size(inn))
        return F.ExpertWeights.make(data, qtype, out, inn)

    def test_valid_baseline(self):
        ffn = F.ExpertFFN(self.w(out=6, inn=4), self.w(out=6, inn=4), self.w(out=4, inn=6))
        self.assertEqual((ffn.d_model, ffn.ff), (4, 6))

    def test_projection_shape_agreement(self):
        with self.assertRaises(F.ExpertFFNError) as ctx:
            F.ExpertFFN(self.w(out=6, inn=4), self.w(out=5, inn=4), self.w(out=4, inn=6))
        self.assertEqual(ctx.exception.field, "up")
        with self.assertRaises(F.ExpertFFNError) as ctx:
            F.ExpertFFN(self.w(out=6, inn=4), self.w(out=6, inn=4), self.w(out=4, inn=5))
        self.assertEqual(ctx.exception.field, "down")
        with self.assertRaises(F.ExpertFFNError) as ctx:
            F.ExpertFFN(self.w(out=6, inn=4), self.w(out=6, inn=4), self.w(out=3, inn=6))
        self.assertEqual(ctx.exception.field, "down")

    def test_bad_activation(self):
        for bad in ("swish", "", None, 1):
            with self.assertRaises(F.ExpertFFNError) as ctx:
                F.ExpertFFN(self.w(), self.w(), self.w(), activation=bad)
            self.assertEqual(ctx.exception.field, "activation")

    def test_weight_data_must_match_geometry(self):
        for size in (0, 63, 65, 128):
            with self.assertRaises(F.ExpertFFNError) as ctx:
                F.ExpertWeights.make(bytes(size), "F32", 4, 4)
            self.assertEqual(ctx.exception.field, "data")
            self.assertIn("64", str(ctx.exception))

    def test_weight_dimension_and_type_errors(self):
        for bad in (0, -4, True, 4.0):
            with self.assertRaises(F.ExpertFFNError) as ctx:
                F.ExpertWeights.make(bytes(64), "F32", bad, 4)
            self.assertEqual(ctx.exception.field, "out_features")
        with self.assertRaises(F.ExpertFFNError) as ctx:
            F.ExpertWeights.make(bytes(10), "Q8_0", 1, 33)
        self.assertEqual(ctx.exception.field, "in_features")
        for bad in ("IQ4_XS", "nope", 999):
            with self.assertRaises(F.ExpertFFNError) as ctx:
                F.ExpertWeights.make(bytes(4), bad, 1, 256)
            self.assertEqual(ctx.exception.field, "ggml_type")

    def test_weights_are_immutable_and_errors_structured(self):
        w = self.w()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            w.out_features = 9
        err = F.ExpertFFNError("m", field="f")
        self.assertEqual((err.code, err.subsystem, err.field), ("INVALID_EXPERT_FFN", "MOE", "f"))
        self.assertIsInstance(err, ValueError)

    def test_describe(self):
        ffn = F.ExpertFFN(self.w(out=6, inn=4), self.w(out=6, inn=4), self.w(out=4, inn=6), activation="relu",
                          chunk_rows=3)
        d = ffn.describe()
        self.assertEqual((d["d_model"], d["ff"], d["activation"], d["chunk_rows"]), (4, 6, "relu", 3))
        self.assertEqual(d["types"], {"gate": "F32", "up": "F32", "down": "F32"})
        self.assertEqual(d["packed_bytes"], 3 * 6 * 4 * 4)


def write_gguf(path, tensors):
    """Minimal valid GGUF v3: tensors = [(name, ne tuple, type_id, payload)]."""
    s = lambda x: struct.pack("<Q", len(x.encode())) + x.encode()  # noqa: E731
    head = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), 2))
    head += s("general.architecture") + struct.pack("<I", 8) + s("llama")
    head += s("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
    offsets, cur = [], 0
    for _, _, _, payload in tensors:
        cur = (cur + 31) // 32 * 32
        offsets.append(cur)
        cur += len(payload)
    for (name, ne, tid, _), off in zip(tensors, offsets):
        head += s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", n) for n in ne)
        head += struct.pack("<IQ", tid, off)
    while len(head) % 32:
        head += b"\0"
    body = bytearray()
    for (_, _, _, payload), off in zip(tensors, offsets):
        body += b"\0" * (off - len(body)) + payload
    Path(path).write_bytes(bytes(head) + bytes(body))


class RealGgufExpertTests(unittest.TestCase):
    """End to end: stacked Q8_0 expert tensors in a real GGUF -> ExpertSlicer views -> ExpertFFN."""

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory(prefix="atlas364_")
        cls.path = Path(cls._td.name) / "moe.gguf"
        rng = np.random.default_rng(41)
        cls.E, cls.d, cls.ff = 8, 64, 64
        cls.mats = {}
        tensors = []
        for kind, (out_f, in_f) in (("gate", (cls.ff, cls.d)), ("up", (cls.ff, cls.d)), ("down", (cls.d, cls.ff))):
            per = [random_packed(rng, "Q8_0", out_f, in_f) for _ in range(cls.E)]
            cls.mats[kind] = per
            tensors.append((f"blk.0.ffn_{kind}_exps.weight", (in_f, out_f, cls.E), 8, b"".join(per)))
        write_gguf(cls.path, tensors)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_each_expert_matches_its_own_dense_reference(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal((3, self.d)).astype(F32)
        outs = []
        with GgufTensorSource(self.path) as src:
            slicers = {k: ExpertSlicer(src.read_tensor_view(f"blk.0.ffn_{k}_exps.weight"), n_experts=self.E,
                                       out_features=o, in_features=i, ggml_type="Q8_0")
                       for k, (o, i) in (("gate", (self.ff, self.d)), ("up", (self.ff, self.d)), ("down", (self.d, self.ff)))}
            try:
                for e in range(self.E):
                    ffn = F.ExpertFFN.from_slicers(slicers["gate"], slicers["up"], slicers["down"], e)
                    ref = dense_ffn(x.astype(np.float64), oracle_decode("Q8_0", self.mats["gate"][e], self.ff, self.d),
                                    oracle_decode("Q8_0", self.mats["up"][e], self.ff, self.d),
                                    oracle_decode("Q8_0", self.mats["down"][e], self.d, self.ff))
                    got = ffn.forward(x)
                    self.assertGreater(np.abs(ref).max(), 1e-3)
                    self.assertLessEqual(np.abs(got - ref).max(), TOL, f"expert {e}")
                    outs.append(got)
                    self.assertEqual(ffn.describe()["types"]["gate"], "Q8_0")
                    del ffn
            finally:
                for sl in slicers.values():
                    sl.release()
        for a in range(self.E):
            for b in range(a + 1, self.E):
                self.assertGreater(np.abs(outs[a] - outs[b]).max(), 1e-3, f"experts {a} and {b} gave the same output")

    def test_weights_are_read_through_the_mapping_not_copied(self):
        with GgufTensorSource(self.path) as src:
            sl = ExpertSlicer(src.read_tensor_view("blk.0.ffn_gate_exps.weight"), n_experts=self.E,
                              out_features=self.ff, in_features=self.d, ggml_type="Q8_0")
            w = F.ExpertWeights(sl.view(3), sl.ggml_type, sl.out_features, sl.in_features)
            self.assertIsInstance(w.data, memoryview)
            self.assertEqual(bytes(w.data), self.mats["gate"][3])
            self.assertTrue(w.data.readonly)
            w.data.release()
            sl.release()


class CliTests(unittest.TestCase):
    def test_self_check(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(F.main([]), 0)
        self.assertIn(F.PASS_TOKEN, out.getvalue())
        err = float(out.getvalue().split("error vs dense reference:")[1].split()[0])
        self.assertLessEqual(err, TOL)


if __name__ == "__main__":
    result = unittest.main(verbosity=1, exit=False).result
    if result.wasSuccessful() and result.testsRun >= 30:
        print("ATLAS_364_EXPERT_FFN PASS")
        sys.exit(0)
    sys.exit(1)
