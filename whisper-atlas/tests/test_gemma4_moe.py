"""ATLAS-373: Gemma-4 128-expert GeGLU MoE block adapter.

1. Synthetic 128-expert / top-8 forward PARITY: the vectorized sparse block (router + batched dispatch + fused expert
   views) must equal an independent float64 per-token, per-expert Python-loop reference of the documented math.
2. Real weights: layer 0 of ``gemma-4-26B-A4B-it-abliterated.IQ4_XS.gguf`` is loaded (router, all norms, dense MLP,
   lazily decoded experts - IQ4_XS gate_up and Q5_1 down) and run on real token embeddings.  The decode of the lazy
   experts is checked against ggml's own C dequantizers.  There is no llama.cpp numerical reference for the full
   layer on this machine, so for real weights the checks are structural/finite, not a parity claim.

Run: python tests/test_gemma4_moe.py   (also valid under pytest; prints "ATLAS-373 PASS")
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.moe import gemma4_moe as g4  # noqa: E402
from atlas.moe.config import MoEConfig, MoEConfigError  # noqa: E402

E, K, H, I, FF, EPS = 128, 8, 64, 32, 96, 1e-6
REAL = Path(r"C:\Users\Kelly\Desktop\Projects\Models\gemma-4-26B-A4B-it-abliterated.IQ4_XS.gguf")
ENGINE = Path(r"C:\Users\Kelly\Desktop\Projects\HermanBody\evals\engine")
NORMS = ("ffn_norm", "post_ffw_norm_1", "pre_ffw_norm_2", "post_ffw_norm_2", "post_ffw_norm")


def synth_tensors(seed=0, scale_vals=None):
    r = np.random.default_rng(seed)
    n = lambda *s, sd=1.0: torch.from_numpy(r.normal(0, sd, s).astype(np.float32))  # noqa: E731
    t = {"ffn_gate_inp": n(E, H, sd=0.5), "ffn_gate_inp.scale": 1 + n(H, sd=0.2),
         "ffn_gate_up_exps": n(E, 2 * I, H, sd=H ** -0.5), "ffn_down_exps": n(E, H, I, sd=I ** -0.5),
         "ffn_down_exps.scale": torch.from_numpy(r.uniform(0.5, 2.0, E).astype(np.float32)) if scale_vals is None else scale_vals,
         "ffn_gate": n(FF, H, sd=H ** -0.5), "ffn_up": n(FF, H, sd=H ** -0.5), "ffn_down": n(H, FF, sd=FF ** -0.5),
         "layer_output_scale": torch.tensor(0.7)}
    for nm in NORMS:
        t[nm] = 1 + n(H, sd=0.1)
    return t


def build(t):
    cfg = MoEConfig(num_experts=E, top_k=K, norm_topk_prob=True, routing_func="softmax", expert_ffn_dim=I)
    return g4.block_from_tensors(cfg, g4.Gemma4MoEDims(H, I, FF, EPS), t), cfg


# ---------------------------------------------------------------- independent float64 reference
def _rms(x, w=None):
    y = x / np.sqrt(np.mean(x * x) + EPS)
    return y if w is None else y * w


def _gelu(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def reference(h, t):
    """Per-token, per-expert loops in float64: no batching, no shared code with the implementation."""
    f = {k: v.double().numpy() for k, v in t.items()}
    out = np.zeros_like(h, dtype=np.float64)
    picks = []
    for n, x in enumerate(h.astype(np.float64)):
        xd = _rms(x, f["ffn_norm"])
        dense = _rms((f["ffn_down"] @ (_gelu(f["ffn_gate"] @ xd) * (f["ffn_up"] @ xd))), f["post_ffw_norm_1"])
        r = _rms(x) * f["ffn_gate_inp.scale"] * H ** -0.5
        logits = f["ffn_gate_inp"] @ r
        p = np.exp(logits - logits.max()); p /= p.sum()
        top = sorted(range(E), key=lambda e: (-p[e], e))[:K]
        w = np.array([p[e] for e in top]); w /= w.sum()
        picks.append(top)
        x2 = _rms(x, f["pre_ffw_norm_2"])
        moe = np.zeros(H)
        for wi, e in zip(w, top):
            gu = f["ffn_gate_up_exps"][e] @ x2
            a = _gelu(gu[:I]) * gu[I:]
            moe += wi * f["ffn_down_exps.scale"][e] * (f["ffn_down_exps"][e] @ a)
        moe = _rms(moe, f["post_ffw_norm_2"])
        ff = _rms(dense + moe, f["post_ffw_norm"])
        out[n] = (x + ff) * float(f["layer_output_scale"])
    return out, picks


class SyntheticParity(unittest.TestCase):
    def test_128_expert_forward_parity_with_independent_reference(self):
        t = synth_tensors(1)
        block, _ = build(t)
        h = np.random.default_rng(2).normal(size=(37, H)).astype(np.float32)
        got = block(torch.from_numpy(h)).numpy()
        want, picks = reference(h, t)
        self.assertEqual(got.shape, (37, H))
        self.assertTrue(np.allclose(got, want, rtol=2e-4, atol=2e-5), float(np.max(np.abs(got - want))))
        # sparsity is real: many distinct experts used, each token selects exactly 8
        self.assertTrue(all(len(p) == K for p in picks))
        self.assertGreater(len({e for p in picks for e in p}), 40)

    def test_only_selected_experts_run_each_exactly_once(self):
        t = synth_tensors(3)
        block, _ = build(t)
        h = torch.randn(11, H)
        idx, _ = block.router(h)
        block(h)
        used = set(idx.flatten().tolist())
        calls = block.experts.calls
        self.assertEqual({i for i, c in enumerate(calls) if c}, used)
        self.assertTrue(all(c == 1 for c in calls if c), "an expert ran more than once per forward")
        self.assertLess(len(used), E)

    def test_router_weights_are_renormalised_top8_probabilities(self):
        block, _ = build(synth_tensors(4))
        h = torch.randn(9, H)
        idx, w = block.router(h)
        self.assertEqual((tuple(idx.shape), idx.dtype), ((9, K), torch.int64))
        self.assertTrue(torch.allclose(w.sum(-1), torch.ones(9), atol=1e-6))
        self.assertTrue(((w[:, :-1] - w[:, 1:]) >= -1e-7).all(), "weights must be sorted by selection score")
        self.assertTrue(all(len(set(r)) == K for r in idx.tolist()))

    def test_per_expert_scale_is_applied_and_may_be_negative(self):
        t = synth_tensors(5)
        h = np.random.default_rng(6).normal(size=(5, H)).astype(np.float32)
        base, _ = build(t)
        t2 = dict(t); t2["ffn_down_exps.scale"] = -t["ffn_down_exps.scale"]
        flipped, _ = build(t2)
        a, b = base.expert_branch(torch.from_numpy(h)), flipped.expert_branch(torch.from_numpy(h))
        self.assertGreater(float((a - b).abs().max()), 1e-3)
        want, _ = reference(h, t2)
        self.assertTrue(np.allclose(flipped(torch.from_numpy(h)).numpy(), want, rtol=2e-4, atol=2e-5))

    def test_negative_controls_reference_detects_wrong_semantics(self):
        t = synth_tensors(7)
        h = np.random.default_rng(8).normal(size=(6, H)).astype(np.float32)
        want, _ = reference(h, t)
        block, _ = build(t)
        self.assertTrue(np.allclose(block(torch.from_numpy(h)).numpy(), want, rtol=2e-4, atol=2e-5))
        # swapped gate/up halves
        t2 = dict(t); gu = t["ffn_gate_up_exps"]
        t2["ffn_gate_up_exps"] = torch.cat([gu[:, I:], gu[:, :I]], dim=1)
        swapped, _ = build(t2)
        self.assertFalse(np.allclose(swapped(torch.from_numpy(h)).numpy(), want, rtol=2e-4, atol=2e-5))
        # ignoring the router scale
        t3 = dict(t); t3["ffn_gate_inp.scale"] = torch.ones(H)
        noscale, _ = build(t3)
        self.assertFalse(np.allclose(noscale(torch.from_numpy(h)).numpy(), want, rtol=2e-4, atol=2e-5))

    def test_structure_residual_and_layer_scale(self):
        t = synth_tensors(9)
        for nm in NORMS[1:]:
            t[nm] = torch.zeros(H)          # silence both branches' post-norms -> only the residual remains
        t["layer_output_scale"] = torch.tensor(0.5)
        block, _ = build(t)
        h = torch.randn(4, H)
        self.assertTrue(torch.allclose(block(h), h * 0.5, atol=1e-6))

    def test_batch_dims_dtypes_and_determinism(self):
        t = synth_tensors(10)
        block, _ = build(t)
        h = torch.randn(3, 5, H)
        a = block(h)
        self.assertEqual(tuple(a.shape), (3, 5, H))
        self.assertTrue(torch.allclose(a.reshape(15, H), block(h.reshape(15, H)), atol=1e-6))
        self.assertTrue(torch.equal(block(h), a))
        for dt in (torch.float16, torch.bfloat16):
            h_dt = h.to(dt)
            y = block(h_dt)
            self.assertEqual(y.dtype, dt)
            self.assertTrue(torch.isfinite(y.float()).all())
            # reference: the same (rounded) inputs through the float32 path, so the only difference is output rounding.
            # (Comparing with the unrounded fp32 input would be wrong: rounding may legitimately flip a borderline expert.)
            same_inputs = block(h_dt.float())
            self.assertTrue(np.allclose(y.float().numpy(), same_inputs.numpy(), rtol=0.02, atol=0.02), dt)

    def test_validation_errors(self):
        t = synth_tensors(11)
        block, cfg = build(t)
        with self.assertRaises(ValueError):
            block(torch.randn(3, H + 1))
        with self.assertRaises(ValueError):
            block(torch.randn(H))
        bad = torch.randn(2, H); bad[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            block(bad)
        with self.assertRaises(ValueError):
            g4.Gemma4Router(cfg, torch.zeros(E - 1, H), torch.ones(H), EPS)
        with self.assertRaises(ValueError):
            g4.Gemma4Router(cfg, torch.zeros(E, H), torch.ones(H + 1), EPS)
        with self.assertRaises(ValueError):
            g4.FusedExperts(torch.zeros(E, 2 * I, H), torch.zeros(E - 1, H, I), torch.ones(E))
        miss = {k: v for k, v in t.items() if k != "post_ffw_norm"}
        with self.assertRaises(KeyError):
            build(miss)
        with self.assertRaises(ValueError):
            g4.Gemma4MoEBlock(cfg, g4.Gemma4MoEDims(H, I, FF, EPS), block.router, [lambda x: x] * 5,   # 5 experts != 128
                              t["ffn_gate"], t["ffn_up"], t["ffn_down"], {n: t[n] for n in NORMS})


# ---------------------------------------------------------------- real GGUF
def _ggml():
    os.add_dll_directory(str(ENGINE))
    return ctypes.CDLL(str(ENGINE / "ggml-base.dll"))


def _oracle(fn_name, raw, numel):
    lib = _ggml()
    fn = getattr(lib, fn_name)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    fn.restype = None
    buf = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint8))
    out = np.empty(numel, dtype=np.float32)
    fn(buf.ctypes.data, out.ctypes.data, numel)
    return out


class RealGemma4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from atlas.backends.cuda_q_legacy import dequantize as dq_legacy
        from atlas.quant.i_quants import dequantize_iq4_xs
        from atlas.quant.iquant_dispatch import decode_q6_k
        from atlas.sources.gguf_source import GgufTensorSource
        cls.src = GgufTensorSource(REAL, packed_quants=True)
        cls.info = {t.name: t for t in cls.src.list_tensors()}
        cls.views = []
        cls.dq_legacy, cls.dq_iq4xs, cls.dq_q6k = staticmethod(dq_legacy), staticmethod(dequantize_iq4_xs), staticmethod(decode_q6_k)

    @classmethod
    def tearDownClass(cls):
        for v in cls.views:
            v.release()
        cls.src.close()

    def raw(self, name):
        v = self.src.read_tensor_view(name)
        self.views.append(v)
        return v

    def f32(self, name):
        shape = tuple(reversed(self.info[name].shape))
        return torch.from_numpy(np.frombuffer(self.raw(name), dtype="<f4").reshape(shape).copy())

    def dense_matrix(self, name):
        info = self.info[name]
        in_f, out_f = info.shape
        raw = bytes(self.raw(name))
        if info.dtype == "IQ4_XS":
            w = self.dq_iq4xs(raw, in_f * out_f)
        elif info.dtype == "Q5_1":
            w = self.dq_legacy("Q5_1", torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, 24)).numpy().reshape(-1)
        else:
            self.fail(f"unexpected dtype {info.dtype} for {name}")
        return torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32).reshape(out_f, in_f))

    def expert_loader(self, layer=0):
        gu, dn, sc = f"blk.{layer}.ffn_gate_up_exps.weight", f"blk.{layer}.ffn_down_exps.weight", self.f32(f"blk.{layer}.ffn_down_exps.scale")
        gu_view, dn_view = self.raw(gu), self.raw(dn)
        g_in, g_out, _ = self.info[gu].shape          # (2816, 1408, 128) IQ4_XS
        d_in, d_out, _ = self.info[dn].shape          # (704, 2816, 128) Q5_1
        g_bytes, d_bytes = g_in * g_out // 256 * 136, d_in * d_out // 32 * 24

        def load(i):
            gu_raw = bytes(gu_view[i * g_bytes:(i + 1) * g_bytes])
            dn_raw = bytes(dn_view[i * d_bytes:(i + 1) * d_bytes])
            gate_up = self.dq_iq4xs(gu_raw, g_in * g_out).reshape(g_out, g_in)
            down = self.dq_legacy("Q5_1", torch.frombuffer(bytearray(dn_raw), dtype=torch.uint8).reshape(-1, 24)).numpy().reshape(d_out, d_in)
            return torch.from_numpy(gate_up.copy()), torch.from_numpy(down.copy()), float(sc[i])
        return load, g_bytes, d_bytes

    def test_config_from_real_gguf_metadata(self):
        cfg, dims = g4.gemma4_moe_config(self.src.metadata())
        self.assertEqual((cfg.num_experts, cfg.top_k, cfg.expert_ffn_dim), (128, 8, 704))
        self.assertEqual((dims.hidden, dims.dense_ff), (2816, 2112))
        self.assertAlmostEqual(dims.eps, 1e-6, places=9)
        with self.assertRaises(MoEConfigError):
            g4.gemma4_moe_config({"general.architecture": "llama"})
        meta = dict(self.src.metadata()); del meta["gemma4.expert_count"]
        with self.assertRaises(MoEConfigError):
            g4.gemma4_moe_config(meta)

    def test_lazily_decoded_real_experts_match_ggml_c_decoders(self):
        load, g_bytes, d_bytes = self.expert_loader()
        for i in (0, 77, 127):
            gate_up, down, scale = load(i)
            gu_raw = bytes(self.raw("blk.0.ffn_gate_up_exps.weight")[i * g_bytes:(i + 1) * g_bytes])
            dn_raw = bytes(self.raw("blk.0.ffn_down_exps.weight")[i * d_bytes:(i + 1) * d_bytes])
            want_gu = _oracle("dequantize_row_iq4_xs", gu_raw, 1408 * 2816).reshape(1408, 2816)
            want_dn = _oracle("dequantize_row_q5_1", dn_raw, 2816 * 704).reshape(2816, 704)
            self.assertTrue(np.allclose(gate_up.numpy(), want_gu, rtol=1e-5, atol=1e-6 * np.abs(want_gu).max()), i)
            self.assertTrue(np.allclose(down.numpy(), want_dn, rtol=1e-5, atol=1e-6 * np.abs(want_dn).max()), i)
            self.assertGreater(float(np.std(want_gu)), 0.0)
            self.assertTrue(math.isfinite(scale))

    def test_real_layer0_block_runs_with_lazy_experts_on_real_embeddings(self):
        cfg, dims = g4.gemma4_moe_config(self.src.metadata())
        load, _, _ = self.expert_loader()
        lazy = g4.LazyExperts(cfg.num_experts, load)
        router = g4.Gemma4Router(cfg, self.f32("blk.0.ffn_gate_inp.weight"), self.f32("blk.0.ffn_gate_inp.scale"), dims.eps)
        norms = {n: self.f32(f"blk.0.{n}.weight") for n in NORMS}
        block = g4.Gemma4MoEBlock(cfg, dims, router, lazy, self.dense_matrix("blk.0.ffn_gate.weight"),
                                  self.dense_matrix("blk.0.ffn_up.weight"), self.dense_matrix("blk.0.ffn_down.weight"),
                                  norms, float(self.f32("blk.0.layer_output_scale.weight")[0]))
        # real token embeddings (Q6_K rows of token_embd), scaled by sqrt(H) as Gemma does
        emb_raw = self.raw("token_embd.weight")
        row_bytes = 2816 // 256 * 210
        ids = [2, 106, 1000, 5000, 20000, 150000]
        h = torch.from_numpy(np.stack([self.dq_q6k(bytes(emb_raw[t * row_bytes:(t + 1) * row_bytes]), 2816) for t in ids])) * math.sqrt(2816)
        self.assertTrue(torch.isfinite(h).all())
        idx, w = router(h)
        out = block(h)
        self.assertEqual(tuple(out.shape), (6, 2816))
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreater(float(out.std()), 0.0)
        self.assertTrue(torch.allclose(w.sum(-1), torch.ones(6), atol=1e-5))
        used = set(idx.flatten().tolist())
        self.assertEqual(set(lazy.loaded), used)                    # only the selected experts were ever decoded
        self.assertLessEqual(len(lazy.loaded), 6 * 8)
        self.assertLess(len(lazy.loaded), 128)
        self.assertGreater(len({tuple(r) for r in idx.tolist()}), 1)  # different tokens route differently


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if res.wasSuccessful() and not res.skipped:
        print(f"ATLAS-373 PASS ({res.testsRun} tests)")
        return 0
    print("ATLAS-373 FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
