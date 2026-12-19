"""End-to-end 1-layer and full-stack forward-pass parity tests (ATLAS3-079).

The candidate is a CUDA transformer block: RMSNorm, GQA attention through the
ATLAS CUDA kernel (ATLAS3-049), and a SwiGLU MLP, with residuals. The reference
is the same block computed entirely in float64 NumPy, with the float64 GQA
oracle. The tests check parity of one layer and of a 4-layer stack, plus
causality, determinism and input validation.

RoPE is not part of this block. It is covered by the context-shift tests
(ATLAS3-076), so this file checks the block structure and the numerics only.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

RUNTIME = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\native\runtime"
WHISPER_ATLAS = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas"
for p in (WHISPER_ATLAS, RUNTIME, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

import cuda_gqa_attn as ga  # noqa: E402

torch = pytest.importorskip("torch")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")

EPS = 1e-6
ATOL = 2e-3   # float32 GPU vs float64 reference


# ---- weights ----------------------------------------------------------------------

def make_layer(rng, hidden, n_heads, n_kv, ffn):
    d = hidden // n_heads
    s = 1.0 / np.sqrt(hidden)
    return {
        "n1": 1.0 + 0.1 * rng.standard_normal(hidden),
        "n2": 1.0 + 0.1 * rng.standard_normal(hidden),
        "wq": rng.standard_normal((hidden, n_heads * d)) * s,
        "wk": rng.standard_normal((hidden, n_kv * d)) * s,
        "wv": rng.standard_normal((hidden, n_kv * d)) * s,
        "wo": rng.standard_normal((n_heads * d, hidden)) * s,
        "wg": rng.standard_normal((hidden, ffn)) * s,
        "wu": rng.standard_normal((hidden, ffn)) * s,
        "wd": rng.standard_normal((ffn, hidden)) / np.sqrt(ffn),
    }


def make_stack(seed, n_layers, hidden=32, n_heads=4, n_kv=2, ffn=64):
    rng = np.random.default_rng(seed)
    return [make_layer(rng, hidden, n_heads, n_kv, ffn) for _ in range(n_layers)], n_heads, n_kv


# ---- float64 reference ------------------------------------------------------------

def _rms(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * w


def _silu(x):
    return x / (1.0 + np.exp(-x))


def ref_layer(x, L, n_heads, n_kv):
    S, hidden = x.shape
    if n_kv <= 0 or n_heads % n_kv:
        raise ga.GQAError("n_heads must be a multiple of n_kv")
    d = hidden // n_heads
    xn = _rms(x, L["n1"])
    q = (xn @ L["wq"]).reshape(S, n_heads, d).transpose(1, 0, 2)
    k = (xn @ L["wk"]).reshape(S, n_kv, d).transpose(1, 0, 2)
    v = (xn @ L["wv"]).reshape(S, n_kv, d).transpose(1, 0, 2)
    a = ga.gqa_attention_reference(q, k, v, pos0=0, causal=True)          # (H,S,d)
    o = a.transpose(1, 0, 2).reshape(S, n_heads * d) @ L["wo"]
    x1 = x + o
    xn2 = _rms(x1, L["n2"])
    g = _silu(xn2 @ L["wg"]) * (xn2 @ L["wu"])
    return x1 + g @ L["wd"]


def ref_stack(x, layers, n_heads, n_kv):
    h = x.astype(np.float64)
    for L in layers:
        h = ref_layer(h, L, n_heads, n_kv)
    return h


# ---- CUDA candidate -------------------------------------------------------------------

def _t(a, dev):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)


def cuda_layer(x_t, L, n_heads, n_kv, dev):
    S, hidden = x_t.shape
    d = hidden // n_heads

    def rms(t, w):
        return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + EPS) * w

    xn = rms(x_t, _t(L["n1"], dev))
    q = (xn @ _t(L["wq"], dev)).reshape(S, n_heads, d).permute(1, 0, 2).contiguous()
    k = (xn @ _t(L["wk"], dev)).reshape(S, n_kv, d).permute(1, 0, 2).contiguous()
    v = (xn @ _t(L["wv"], dev)).reshape(S, n_kv, d).permute(1, 0, 2).contiguous()
    a = ga.gqa_attention_cuda(q, k, v, pos0=0, causal=True)               # (H,S,d)
    o = a.permute(1, 0, 2).reshape(S, n_heads * d) @ _t(L["wo"], dev)
    x1 = x_t + o
    xn2 = rms(x1, _t(L["n2"], dev))
    g = torch.nn.functional.silu(xn2 @ _t(L["wg"], dev)) * (xn2 @ _t(L["wu"], dev))
    return x1 + g @ _t(L["wd"], dev)


def cuda_stack(x, layers, n_heads, n_kv):
    dev = "cuda:0"
    h = _t(x, dev)
    for L in layers:
        h = cuda_layer(h, L, n_heads, n_kv, dev)
    torch.cuda.synchronize()
    return h.cpu().numpy().astype(np.float64)


def rel_err(a, b):
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-12))


# ---- 1-layer parity ------------------------------------------------------------------------

@needs_cuda
def test_single_layer_matches_reference():
    layers, H, Hkv = make_stack(1, 1)
    x = np.random.default_rng(2).standard_normal((12, 32))
    ref = ref_stack(x, layers, H, Hkv)
    got = cuda_stack(x, layers, H, Hkv)
    assert got.shape == ref.shape
    assert rel_err(got, ref) < ATOL


@needs_cuda
def test_single_layer_decode_length_one_matches_reference():
    layers, H, Hkv = make_stack(3, 1)
    x = np.random.default_rng(4).standard_normal((1, 32))
    ref = ref_stack(x, layers, H, Hkv)
    got = cuda_stack(x, layers, H, Hkv)
    assert rel_err(got, ref) < ATOL


@needs_cuda
def test_single_layer_mha_case_matches_reference():
    layers, H, Hkv = make_stack(5, 1, n_heads=4, n_kv=4)
    x = np.random.default_rng(6).standard_normal((9, 32))
    assert rel_err(cuda_stack(x, layers, H, Hkv), ref_stack(x, layers, H, Hkv)) < ATOL


@needs_cuda
def test_single_layer_mqa_case_matches_reference():
    layers, H, Hkv = make_stack(7, 1, n_heads=4, n_kv=1)
    x = np.random.default_rng(8).standard_normal((10, 32))
    assert rel_err(cuda_stack(x, layers, H, Hkv), ref_stack(x, layers, H, Hkv)) < ATOL


# ---- full stack ------------------------------------------------------------------------------

@needs_cuda
def test_four_layer_stack_matches_reference():
    layers, H, Hkv = make_stack(11, 4)
    x = np.random.default_rng(12).standard_normal((16, 32))
    ref = ref_stack(x, layers, H, Hkv)
    got = cuda_stack(x, layers, H, Hkv)
    assert rel_err(got, ref) < ATOL


@needs_cuda
def test_stack_depth_changes_output():
    layers, H, Hkv = make_stack(13, 3)
    x = np.random.default_rng(14).standard_normal((6, 32))
    one = cuda_stack(x, layers[:1], H, Hkv)
    three = cuda_stack(x, layers, H, Hkv)
    assert rel_err(one, three) > 1e-3


@needs_cuda
def test_residual_path_is_present():
    # With all projection weights zero, the block is the identity.
    layers, H, Hkv = make_stack(15, 2)
    for L in layers:
        for key in ("wo", "wg", "wu", "wd"):
            L[key] = np.zeros_like(L[key])
    x = np.random.default_rng(16).standard_normal((5, 32))
    assert rel_err(cuda_stack(x, layers, H, Hkv), x) < 1e-6


# ---- structural properties --------------------------------------------------------------------

@needs_cuda
def test_causality_future_token_does_not_change_past_outputs():
    layers, H, Hkv = make_stack(17, 2)
    x = np.random.default_rng(18).standard_normal((10, 32))
    base = cuda_stack(x, layers, H, Hkv)
    x2 = x.copy()
    x2[7:] += 5.0
    perturbed = cuda_stack(x2, layers, H, Hkv)
    assert rel_err(base[:7], perturbed[:7]) < 1e-5
    assert rel_err(base[7:], perturbed[7:]) > 1e-3


@needs_cuda
def test_forward_is_deterministic():
    layers, H, Hkv = make_stack(19, 2)
    x = np.random.default_rng(20).standard_normal((8, 32))
    a = cuda_stack(x, layers, H, Hkv)
    b = cuda_stack(x, layers, H, Hkv)
    np.testing.assert_array_equal(a, b)


@needs_cuda
def test_output_shape_preserved():
    layers, H, Hkv = make_stack(21, 1)
    for s in (1, 3, 20):
        x = np.random.default_rng(s).standard_normal((s, 32))
        assert cuda_stack(x, layers, H, Hkv).shape == (s, 32)


def test_reference_is_finite_on_zero_input():
    layers, H, Hkv = make_stack(23, 1)
    out = ref_stack(np.zeros((4, 32)), layers, H, Hkv)
    assert np.all(np.isfinite(out))


def test_reference_layer_is_causal():
    layers, H, Hkv = make_stack(25, 1)
    x = np.random.default_rng(26).standard_normal((8, 32))
    base = ref_layer(x, layers[0], H, Hkv)
    x2 = x.copy()
    x2[5:] += 3.0
    pert = ref_layer(x2, layers[0], H, Hkv)
    np.testing.assert_allclose(base[:5], pert[:5], atol=1e-12)


def test_reference_rejects_bad_head_ratio():
    layers, _, _ = make_stack(27, 1)
    with pytest.raises(ga.GQAError):
        ref_layer(np.zeros((3, 32)), layers[0], 4, 3)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-079-R2 PASS")
    raise SystemExit(code)
