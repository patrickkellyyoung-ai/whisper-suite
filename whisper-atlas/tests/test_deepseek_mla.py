"""ATLAS-388 acceptance: DeepSeek-V2 MLA against an independent naive reference.

The reference below is written with explicit Python loops (projections, RMSNorm,
half-split RoPE, masked softmax), so it shares no vectorised code with
``atlas/arch/deepseek_mla.py``. Agreement within 1e-4 is the acceptance
criterion from the ticket.

Pass token: ATLAS-388 PASS
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.arch.deepseek_mla import (  # noqa: E402
    MLACache,
    MLAConfig,
    MLAWeights,
    apply_rope,
    mla_decode_step,
    mla_forward,
    rms_norm,
)

CFG = MLAConfig(
    hidden_size=12,
    num_heads=3,
    qk_nope_head_dim=4,
    qk_rope_head_dim=2,
    v_head_dim=3,
    kv_lora_rank=5,
    rope_theta=10_000.0,
)


def naive_rms(x, w, eps):
    out = []
    for row in x:
        ms = sum(v * v for v in row) / len(row)
        scale = 1.0 / math.sqrt(ms + eps)
        out.append([row[i] * scale * w[i] for i in range(len(row))])
    return out


def naive_rope(x, pos, theta):
    """x: (T, d) half-split rotary embedding via explicit complex rotation."""
    t, d = len(x), len(x[0])
    half = d // 2
    out = [[0.0] * d for _ in range(t)]
    for i in range(t):
        for j in range(half):
            angle = pos[i] / (theta ** (j / half))
            c, s = math.cos(angle), math.sin(angle)
            x1, x2 = x[i][j], x[i][j + half]
            out[i][j] = x1 * c - x2 * s
            out[i][j + half] = x1 * s + x2 * c
    return out


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
            for i in range(len(a))]


def naive_mla(x, cfg, w, causal=True):
    """x: (batch, seq, hidden). Returns (batch, seq, hidden)."""
    batch, seq, _ = x.shape
    heads, nope = cfg.num_heads, cfg.qk_nope_head_dim
    rope_dim, vdim, rank = cfg.qk_rope_head_dim, cfg.v_head_dim, cfg.kv_lora_rank

    q_all = matmul(x.reshape(-1, cfg.hidden_size).tolist(), w.q_proj.tolist())
    kv_a = matmul(x.reshape(-1, cfg.hidden_size).tolist(), w.kv_a_proj.tolist())
    latent = naive_rms([r[:rank] for r in kv_a], w.kv_norm.tolist(), cfg.rms_eps)
    kv = matmul(latent, w.kv_b_proj.tolist())

    outputs = []
    for b in range(batch):
        rows = []
        for s in range(seq):
            flat = b * seq + s
            q = q_all[flat]
            q_nope = [[q[h * cfg.qk_head_dim + j] for j in range(nope)] for h in range(heads)]
            q_pe_raw = [[q[h * cfg.qk_head_dim + nope + j] for j in range(rope_dim)]
                        for h in range(heads)]
            q_pe = [naive_rope([row], [s], cfg.rope_theta)[0] for row in q_pe_raw]

            keys, vals = [], []
            for t in range(seq):
                if causal and t > s:
                    continue
                f = b * seq + t
                # Per-head layout: [k_nope | v] for each head.
                k_nope = [[kv[f][h * (nope + vdim) + j] for j in range(nope)]
                          for h in range(heads)]
                v = [[kv[f][h * (nope + vdim) + nope + j] for j in range(vdim)]
                     for h in range(heads)]
                k_pe = naive_rope([kv_a[f][rank:]], [t], cfg.rope_theta)[0]
                keys.append((k_nope, k_pe))
                vals.append(v)

            ctx = [[0.0] * vdim for _ in range(heads)]
            for h in range(heads):
                logits = []
                for (k_nope, k_pe) in keys:
                    score = sum(q_nope[h][j] * k_nope[h][j] for j in range(nope))
                    score += sum(q_pe[h][j] * k_pe[j] for j in range(rope_dim))
                    logits.append(score * cfg.scale)
                mx = max(logits)
                exps = [math.exp(v - mx) for v in logits]
                total = sum(exps)
                for idx, e in enumerate(exps):
                    wgt = e / total
                    for j in range(vdim):
                        ctx[h][j] += wgt * vals[idx][h][j]
            flat_ctx = [ctx[h][j] for h in range(heads) for j in range(vdim)]
            rows.append([sum(flat_ctx[k] * w.o_proj[k][j] for k in range(len(flat_ctx)))
                         for j in range(cfg.hidden_size)])
        outputs.append(rows)
    return np.asarray(outputs, dtype=np.float64)


class TestMLANumerics(unittest.TestCase):
    def setUp(self):
        self.weights = MLAWeights.random(CFG, seed=13)
        rng = np.random.default_rng(13)
        self.x = rng.standard_normal((2, 4, CFG.hidden_size))

    def test_rms_norm_matches_manual(self):
        x = np.asarray([[3.0, 4.0, 0.0], [1.0, -1.0, 2.0]])
        w = np.asarray([1.0, 0.5, 2.0])
        got = rms_norm(x, w, 1e-6)
        expected = np.asarray(naive_rms(x.tolist(), w.tolist(), 1e-6))
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)

    def test_rope_matches_manual_and_preserves_pair_norm(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal((6, 8))
        got = apply_rope(x, np.arange(6), 10_000.0)
        expected = np.asarray(naive_rope(x.tolist(), list(range(6)), 10_000.0))
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
        pairs = (got[:, :4] ** 2 + got[:, 4:] ** 2)
        original = (x[:, :4] ** 2 + x[:, 4:] ** 2)
        np.testing.assert_allclose(pairs, original, atol=1e-12)

    def test_attention_matches_naive_reference_within_1e4(self):
        got, _ = mla_forward(self.x, CFG, self.weights)
        expected = naive_mla(self.x, CFG, self.weights, causal=True)
        err = np.max(np.abs(got - expected))
        self.assertLess(err, 1e-4, f"max error {err}")

    def test_non_causal_attention_matches_reference(self):
        got, _ = mla_forward(self.x[:, :3], CFG, self.weights, causal=False)
        expected = naive_mla(self.x[:, :3], CFG, self.weights, causal=False)
        err = np.max(np.abs(got - expected))
        self.assertLess(err, 1e-4, f"max error {err}")

    def test_causal_mask_blocks_future_tokens(self):
        # Changing the final token must not alter earlier outputs.
        changed = self.x.copy()
        changed[:, -1, :] += 5.0
        base_out, _ = mla_forward(self.x, CFG, self.weights)
        changed_out, _ = mla_forward(changed, CFG, self.weights)
        np.testing.assert_allclose(base_out[:, :-1], changed_out[:, :-1], atol=1e-12)
        self.assertGreater(np.max(np.abs(base_out[:, -1] - changed_out[:, -1])), 1e-6)

    def test_incremental_decode_matches_prefill(self):
        prefill, _ = mla_forward(self.x, CFG, self.weights)
        cache = MLACache.empty(self.x.shape[0], CFG)
        step_out = None
        for t in range(self.x.shape[1]):
            step_out, cache = mla_decode_step(
                self.x[:, t:t + 1], CFG, self.weights, cache, position=t
            )
            self.assertEqual(cache.length, t + 1)
            self.assertEqual(cache.latent.shape[2], CFG.kv_lora_rank)
        err = np.max(np.abs(step_out[:, 0] - prefill[:, -1]))
        self.assertLess(err, 1e-6, f"decode drift {err}")

    def test_cache_only_stores_compressed_latent(self):
        _, cache = mla_forward(self.x, CFG, self.weights)
        self.assertEqual(cache.latent.shape, (2, 4, CFG.kv_lora_rank))
        self.assertEqual(cache.k_pe.shape, (2, 4, CFG.qk_rope_head_dim))
        full_kv = 2 * 4 * CFG.num_heads * (CFG.qk_nope_head_dim + CFG.v_head_dim)
        self.assertLess(cache.latent.size + cache.k_pe.size, full_kv)

    def test_shape_and_config_validation(self):
        with self.assertRaises(ValueError):
            mla_forward(self.x[:, :, :-1], CFG, self.weights)
        bad_cfg = MLAConfig(12, 3, 4, 3, 3, 5)  # odd rope dim
        with self.assertRaises(ValueError):
            mla_forward(self.x, bad_cfg, self.weights)
        bad_w = MLAWeights.random(CFG, seed=1)
        bad_w.q_proj = bad_w.q_proj[:, :-1]
        with self.assertRaises(ValueError):
            mla_forward(self.x, CFG, bad_w)
        with self.assertRaises(ValueError):
            mla_decode_step(self.x[:, :2], CFG, self.weights, MLACache.empty(2, CFG))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestMLANumerics)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print("ATLAS-388 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
