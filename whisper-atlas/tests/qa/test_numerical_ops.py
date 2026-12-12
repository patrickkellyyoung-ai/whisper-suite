# -*- coding: utf-8 -*-
"""ATLAS-283: Numerical QA reference suite for tensor & transformer ops.

This is the Quality Squad's independent reference implementation of the core
FP32 kernels that whisper_atlas ships in Rust (atlas_core/src/ops/*.rs). It is
deliberately written in pure Python with f64 accumulation so it can serve as a
ground-truth oracle: every reference op here mirrors the documented semantics
of the corresponding Rust kernel, and the tests pin down the exact numerical
behaviour (tolerances, edge cases, error handling) that a port must reproduce.

Covered ops (each with a reference implementation + property/edge tests):

  * matmul_bt   - C = A @ B^T, cache-blocked tiled matmul (ATLAS-102)
  * rms_norm    - x * rsqrt(mean(x^2) + eps) * w, f64 reduction (ATLAS-105)
  * layer_norm  - (x - mean) / sqrt(var + eps) * w + b, biased var (ATLAS-105)
  * softmax     - max-subtracted, f64 accumulation, NaN rejected (ATLAS-107)
  * causal_mask - future positions -> -inf, offset-aware (ATLAS-107)
  * rope        - HF-style rotary embedding, adjacent pairs (ATLAS-106)
  * silu/gelu   - exact activations, stable sigmoid / A&S erf (ATLAS-104)
  * swiglu      - silu(gate) * up (ATLAS-104)

Run directly (prints a PASS token) or under pytest:

    python tests/qa/test_numerical_ops.py
    python -m pytest tests/qa/test_numerical_ops.py -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Reference implementations (pure Python, f64 accumulation where the Rust
# kernels accumulate in f64). These are the oracle the tests assert against.
# ---------------------------------------------------------------------------

NEG_INF = float("-inf")


def matmul_bt(a, b, m, k, n, block=32):
    """C = A @ B^T. a is row-major [m,k], b is row-major [n,k] (already
    transposed for the multiply), result is row-major [m,n]. Mirrors the
    cache-blocked kernel: within a tile the contraction is sequential in k,
    so results are deterministic run-to-run."""
    if block < 1:
        raise ValueError("matmul block size must be at least 1")
    if len(a) != m * k:
        raise ValueError(f"A slice has {len(a)} elements, expected {m * k}")
    if len(b) != n * k:
        raise ValueError(f"B slice has {len(b)} elements, expected {n * k}")
    c = [0.0] * (m * n)
    if m == 0 or n == 0 or k == 0:
        return c
    for i in range(m):
        a_row = i * k
        c_row = i * n
        for j in range(n):
            b_row = j * k
            acc = 0.0
            for t in range(k):
                acc += a[a_row + t] * b[b_row + t]
            c[c_row + j] = acc
    return c


def rms_norm(x, weight, eps):
    """x * rsqrt(mean(x^2) + eps) * w. f64 reduction, f32 output."""
    if eps < 0 or not math.isfinite(eps):
        raise ValueError("eps must be finite and >= 0")
    if len(x) != len(weight):
        raise ValueError(f"norm length mismatch: input {len(x)}, weight {len(weight)}")
    if not x:
        return []
    mean_sq = sum(float(v) * float(v) for v in x) / len(x)
    scale = 1.0 / math.sqrt(mean_sq + float(eps))
    return [float(v) * scale * float(w) for v, w in zip(x, weight)]


def layer_norm(x, weight, bias, eps):
    """(x - mean) / sqrt(var + eps) * w + b, biased variance (divide by N)."""
    if eps < 0 or not math.isfinite(eps):
        raise ValueError("eps must be finite and >= 0")
    if len(x) != len(weight) or len(x) != len(bias):
        raise ValueError("norm length mismatch")
    if not x:
        return []
    n = len(x)
    mean = sum(float(v) for v in x) / n
    var = sum((float(v) - mean) ** 2 for v in x) / n
    inv_std = 1.0 / math.sqrt(var + float(eps))
    return [(float(v) - mean) * inv_std * float(w) + float(b)
            for v, w, b in zip(x, weight, bias)]


def softmax(row):
    """Max-subtracted softmax. NaN is rejected; +inf saturates (mass shared
    evenly among the +inf positions, finite positions get 0); an all-masked
    row becomes all zeros. f64 accumulation."""
    if any(isinstance(v, float) and math.isnan(v) for v in row):
        raise ValueError("NaN logit; refusing to propagate it")
    if not row:
        return []
    positives = [v for v in row if v == float("inf")]
    if positives:
        share = 1.0 / len(positives)
        return [share if v == float("inf") else 0.0 for v in row]
    finite = [v for v in row if math.isfinite(v)]
    if not finite:
        return [0.0] * len(row)
    max_logit = max(finite)
    exps = [math.exp(float(v) - float(max_logit)) for v in row]
    total = sum(exps)
    return [e / total for e in exps]


def causal_mask(scores, rows, cols, offset):
    """Query row i is at absolute position offset+i; every key j with
    j > offset+i is set to -inf. Never unmasks an existing -inf."""
    if len(scores) != rows * cols:
        raise ValueError(f"buffer has {len(scores)} elements, expected {rows * cols}")
    out = list(scores)
    for i in range(rows):
        last_visible = min(offset + i, cols - 1)
        for j in range(last_visible + 1, cols):
            out[i * cols + j] = NEG_INF
    return out


def attention_softmax(scores, rows, cols, offset, scale):
    """Scale, then causal mask, then row softmax (scale before mask)."""
    scaled = [v * scale for v in scores]
    masked = causal_mask(scaled, rows, cols, offset)
    return [p for row in (masked[i * cols:(i + 1) * cols] for i in range(rows))
            for p in softmax(row)]


def inv_freq(pair, head_dim, theta):
    return theta ** (-2.0 * pair / head_dim)


def rope_single(x, position, theta):
    """Rotate one head vector (length head_dim) at absolute position.
    Adjacent pairs (2i, 2i+1) by angle position * theta^(-2i/head_dim).
    An odd trailing dim passes through unchanged."""
    if theta <= 0 or not math.isfinite(theta):
        raise ValueError("rope theta must be finite and > 0")
    if not x:
        raise ValueError("head_dim must be at least 1")
    out = list(x)
    head_dim = len(x)
    pairs = head_dim // 2
    for i in range(pairs):
        angle = position * inv_freq(i, head_dim, theta)
        a, b = out[2 * i], out[2 * i + 1]
        out[2 * i] = a * math.cos(angle) - b * math.sin(angle)
        out[2 * i + 1] = a * math.sin(angle) + b * math.cos(angle)
    return out


def rope(x, seq_len, n_heads, head_dim, start_pos, theta):
    """Apply RoPE to a [seq_len, n_heads, head_dim] row-major buffer."""
    if len(x) != seq_len * n_heads * head_dim:
        raise ValueError(f"rope buffer has {len(x)} elements, expected "
                         f"{seq_len * n_heads * head_dim}")
    out = list(x)
    for s in range(seq_len):
        position = start_pos + s
        for h in range(n_heads):
            base = (s * n_heads + h) * head_dim
            out[base:base + head_dim] = rope_single(
                out[base:base + head_dim], position, theta)
    return out


def sigmoid(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def silu(x):
    return x * sigmoid(x)


def _erf(x):
    """Abramowitz & Stegun 7.1.26 rational approximation (|eps| <= 1.5e-7)."""
    sign = -1.0 if x < 0.0 else 1.0
    ax = abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592 + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return sign * (1.0 - poly * math.exp(-ax * ax))


def gelu(x):
    return x * 0.5 * (1.0 + _erf(x / math.sqrt(2.0)))


def swiglu(gate, up):
    if len(gate) != len(up):
        raise ValueError(f"elementwise length mismatch: left {len(gate)}, right {len(up)}")
    return [silu(g) * u for g, u in zip(gate, up)]


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def _close(got, want, atol, what):
    assert len(got) == len(want), f"{what}: length {len(got)} vs {len(want)}"
    for i, (g, w) in enumerate(zip(got, want)):
        assert abs(g - w) <= atol, f"{what}[{i}]: got {g}, want {w} (atol {atol})"


def _lcg(count, seed):
    """Deterministic pseudo-random f32 in [-8, 8) (LCG, no external deps)."""
    state = seed
    out = []
    for _ in range(count):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        unit = (state >> 40) / float(1 << 24)
        out.append(unit * 16.0 - 8.0)
    return out


# ---------------------------------------------------------------------------
# Matmul (ATLAS-102)
# ---------------------------------------------------------------------------

def test_matmul_bt_matches_naive_dot():
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]      # [2,3]
    b = [1.0, 0.0, -1.0, 0.5, 2.0, 1.0]     # [2,3] (B^T rows)
    got = matmul_bt(a, b, 2, 3, 2)
    # C[0,0] = a0·b0 = 1*1 + 2*0 + 3*(-1) = -2
    # C[0,1] = a0·b1 = 1*0.5 + 2*2 + 3*1 = 7.5
    # C[1,0] = a1·b0 = 4*1 + 5*0 + 6*(-1) = -2
    # C[1,1] = a1·b1 = 4*0.5 + 5*2 + 6*1 = 18
    assert got == [-2.0, 7.5, -2.0, 18.0]


def test_matmul_bt_block_size_is_irrelevant():
    a = _lcg(6, 7)
    b = _lcg(6, 11)
    ref = matmul_bt(a, b, 2, 3, 2, block=1)
    for block in (2, 3, 32, 100):
        assert matmul_bt(a, b, 2, 3, 2, block=block) == ref


def test_matmul_bt_empty_and_zero_k():
    # m=0: A is empty but B still carries n*k elements; result is empty.
    assert matmul_bt([], [1.0] * 6, 0, 3, 2) == []
    # k=0: contraction is empty, so every output element is 0.
    assert matmul_bt([], [], 2, 0, 2) == [0.0, 0.0, 0.0, 0.0]


def test_matmul_bt_rejects_bad_shapes():
    try:
        matmul_bt([1.0], [1.0], 2, 3, 2)
        assert False, "expected ValueError"
    except ValueError:
        pass
    try:
        matmul_bt([1.0] * 6, [1.0] * 6, 2, 3, 2, block=0)
        assert False, "expected ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Norms (ATLAS-105)
# ---------------------------------------------------------------------------

def test_rms_norm_known_values():
    # x = [3, 4], w = [1, 1], eps = 0: mean_sq = 25/2 = 12.5, scale = 1/sqrt(12.5)
    got = rms_norm([3.0, 4.0], [1.0, 1.0], 0.0)
    scale = 1.0 / math.sqrt(12.5)
    assert got == [3.0 * scale, 4.0 * scale]


def test_rms_norm_eps_prevents_div_zero():
    got = rms_norm([0.0, 0.0], [1.0, 1.0], 1e-6)
    scale = 1.0 / math.sqrt(1e-6)
    assert got == [0.0, 0.0]
    # A non-zero row with eps=0 is still well-defined.
    got2 = rms_norm([1.0, 1.0], [1.0, 1.0], 0.0)
    assert got2 == [1.0, 1.0]


def test_rms_norm_weight_scales_output():
    x = [1.0, -2.0, 3.0]
    w = [0.5, 2.0, 1.0]
    base = rms_norm(x, [1.0, 1.0, 1.0], 1e-5)
    scaled = rms_norm(x, w, 1e-5)
    for b, s, wi in zip(base, scaled, w):
        assert abs(s - b * wi) < 1e-6


def test_layer_norm_known_values():
    # x = [1, 2, 3]: mean 2, var = (1+0+1)/3 = 2/3, inv_std = 1/sqrt(2/3)
    got = layer_norm([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], 0.0)
    inv = 1.0 / math.sqrt(2.0 / 3.0)
    assert abs(got[0] - (-1.0 * inv)) < 1e-6
    assert abs(got[1]) < 1e-6
    assert abs(got[2] - (1.0 * inv)) < 1e-6


def test_layer_norm_bias_and_weight():
    x = [1.0, 2.0, 3.0]
    w = [2.0, 2.0, 2.0]
    b = [1.0, 1.0, 1.0]
    got = layer_norm(x, w, b, 1e-5)
    base = layer_norm(x, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], 1e-5)
    for g, bb, wi in zip(got, base, w):
        assert abs(g - (bb * wi + 1.0)) < 1e-6


def test_norm_rejects_bad_eps_and_lengths():
    for fn in (rms_norm,):
        try:
            fn([1.0], [1.0], -1.0)
            assert False, "expected ValueError"
        except ValueError:
            pass
    try:
        rms_norm([1.0, 2.0], [1.0], 1e-5)
        assert False, "expected ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Softmax & causal mask (ATLAS-107)
# ---------------------------------------------------------------------------

def test_softmax_uniform_logits():
    got = softmax([3.5] * 8)
    for p in got:
        assert abs(p - 0.125) < 1e-7


def test_softmax_known_two_way_split():
    # [0, ln 2] -> [1/3, 2/3]
    got = softmax([0.0, math.log(2.0)])
    assert abs(got[0] - 1.0 / 3.0) < 1e-6
    assert abs(got[1] - 2.0 / 3.0) < 1e-6


def test_softmax_matches_f64_reference_on_random_rows():
    for n, seed in [(1, 7), (5, 11), (64, 13), (257, 17)]:
        row = _lcg(n, seed)
        got = softmax(row)
        mx = max(row)
        exps = [math.exp(v - mx) for v in row]
        total = sum(exps)
        want = [e / total for e in exps]
        _close(got, want, 1e-6, f"random row n={n}")


def test_softmax_extreme_logits_never_nan():
    row = [1.0e30, 1.0e30 - 1.0, -1.0e30, 0.0, 88.0, 87.0]
    got = softmax(row)
    assert all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in got)
    assert abs(sum(got) - 1.0) < 1e-6


def test_softmax_plus_inf_saturates_and_is_shared():
    got = softmax([0.0, float("inf"), 5.0, float("inf")])
    assert got == [0.0, 0.5, 0.0, 0.5]


def test_softmax_fully_masked_row_is_zeros():
    got = softmax([NEG_INF] * 6)
    assert got == [0.0] * 6


def test_softmax_rejects_nan():
    try:
        softmax([1.0, float("nan"), 2.0])
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_softmax_shift_invariance():
    base = _lcg(32, 23)
    shifted = [v + 120.0 for v in base]
    _close(softmax(shifted), softmax(base), 1e-6, "shift invariance")


def test_causal_mask_hides_future_only():
    got = causal_mask([1.0] * 16, 4, 4, 0)
    for i in range(4):
        for j in range(4):
            if j > i:
                assert got[i * 4 + j] == NEG_INF
            else:
                assert got[i * 4 + j] == 1.0


def test_causal_mask_with_offset_matches_kv_decode():
    got = causal_mask([0.0] * 10, 2, 5, 3)
    for j in range(4):
        assert got[j] == 0.0
    assert got[4] == NEG_INF
    for j in range(5):
        assert got[5 + j] == 0.0


def test_causal_mask_never_unmasks_existing_minus_inf():
    got = causal_mask([NEG_INF] * 3, 1, 3, 0)
    assert got == [NEG_INF] * 3


def test_attention_softmax_scales_before_masking():
    got = attention_softmax([2.0] * 8, 2, 4, 0, 0.5)
    assert got == [1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0]


# ---------------------------------------------------------------------------
# RoPE (ATLAS-106)
# ---------------------------------------------------------------------------

def test_rope_position_zero_is_identity():
    x = [1.0, -2.0, 3.5, 0.25, -0.75, 9.0]
    assert rope_single(x, 0, 10000.0) == x


def test_rope_known_rotation_at_pos1():
    # head_dim=2: single pair has inv_freq = theta^0 = 1, angle = pos radians.
    a, b = 3.0, -1.0
    got = rope_single([a, b], 1, 10000.0)
    c, s = math.cos(1.0), math.sin(1.0)
    assert abs(got[0] - (a * c - b * s)) < 1e-6
    assert abs(got[1] - (a * s + b * c)) < 1e-6


def test_rope_preserves_pair_norm():
    for pos in (1, 17, 128):
        v = rope_single([3.0, -1.0], pos, 10000.0)
        n0 = 3.0 * 3.0 + (-1.0) * (-1.0)
        n1 = v[0] * v[0] + v[1] * v[1]
        assert abs(n0 - n1) < 1e-4, f"norm not preserved at pos {pos}"


def test_rope_frequencies_follow_theta_scaling():
    # head_dim=4, theta=10000: pair0 angle=pos, pair1 angle=pos*0.01.
    got = rope_single([1.0, 2.0, 3.0, 4.0], 128, 10000.0)
    c0, s0 = math.cos(128.0), math.sin(128.0)
    c1, s1 = math.cos(1.28), math.sin(1.28)
    assert abs(got[0] - (1.0 * c0 - 2.0 * s0)) < 1e-5
    assert abs(got[1] - (1.0 * s0 + 2.0 * c0)) < 1e-5
    assert abs(got[2] - (3.0 * c1 - 4.0 * s1)) < 1e-5
    assert abs(got[3] - (3.0 * s1 + 4.0 * c1)) < 1e-5
    assert abs(inv_freq(0, 64, 10000.0) - 1.0) < 1e-9
    assert abs(inv_freq(1, 4, 10000.0) - 0.01) < 1e-7


def test_rope_batched_layout_and_odd_trailing_dim():
    theta = 10000.0
    buf = [(i * 0.25 - 2.0) for i in range(24)]
    got = rope(buf, 3, 2, 4, 17, theta)
    for s in range(3):
        for h in range(2):
            base = (s * 2 + h) * 4
            expect = rope_single(buf[base:base + 4], 17 + s, theta)
            _close(got[base:base + 4], expect, 0.0, "batched equals single")
    # Odd trailing dim passes through unchanged.
    odd = rope_single([1.0, 2.0, 3.0, 4.0, 5.0], 9, theta)
    assert odd[4] == 5.0


def test_rope_rejects_bad_theta_and_length():
    try:
        rope_single([1.0, 2.0], 1, 0.0)
        assert False, "expected ValueError"
    except ValueError:
        pass
    try:
        rope([1.0], 1, 1, 4, 0, 10000.0)
        assert False, "expected ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Activations (ATLAS-104)
# ---------------------------------------------------------------------------

def test_silu_matches_reference_and_saturates():
    cases = {0.0: 0.0, 1.0: 0.7310585786300049, -1.0: -0.2689414213699951,
             2.0: 1.7615941559557646, -2.0: -0.2384058440442353,
             0.5: 0.3112296656009273}
    for x, want in cases.items():
        assert abs(silu(x) - want) < 1e-6, f"silu({x})"
    assert silu(100.0) == 100.0
    assert abs(silu(-100.0)) < 1e-30
    assert math.isfinite(silu(1000.0)) and math.isfinite(silu(-1000.0))
    assert sigmoid(0.0) == 0.5


def test_gelu_exact_matches_reference():
    cases = {0.0: 0.0, 1.0: 0.8413447460685429, -1.0: -0.15865525393145707,
             2.0: 1.9544997361036416, -2.0: -0.04550026389635842,
             0.5: 0.34573123063700655, -0.5: -0.15426876936299345}
    for x, want in cases.items():
        assert abs(gelu(x) - want) < 1e-6, f"gelu({x})"
    assert abs(gelu(3.0) - 2.995950305738461) < 2e-6
    assert abs(gelu(10.0) - 10.0) < 1e-5
    assert abs(gelu(-10.0)) < 1e-15


def test_swiglu_and_length_errors():
    got = swiglu([0.0, 1.0, -1.0, 2.0], [5.0, 2.0, 3.0, 1.0])
    assert abs(got[0]) < 1e-6
    assert abs(got[1] - 1.4621171572600098) < 1e-6
    assert abs(got[2] - (-0.8068242641099853)) < 1e-6
    assert abs(got[3] - 1.7615941559557646) < 1e-6
    try:
        swiglu([], [1.0])
        assert False, "expected ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Determinism & cross-op consistency
# ---------------------------------------------------------------------------

def test_ops_are_deterministic_bit_for_bit():
    row = _lcg(129, 29)
    assert softmax(row) == softmax(row)
    buf = _lcg(24, 5)
    assert rope(buf, 3, 2, 4, 17, 10000.0) == rope(buf, 3, 2, 4, 17, 10000.0)


def test_attention_softmax_row_sums_are_one():
    scores = _lcg(25, 31)
    got = attention_softmax(scores, 5, 5, 0, 1.0)
    for i in range(5):
        row = got[i * 5:(i + 1) * 5]
        for j in range(5):
            if j > i:
                assert row[j] == 0.0, "masked position must carry zero mass"
        assert abs(sum(row) - 1.0) < 1e-6, f"row {i} sums to {sum(row)}"


# ---------------------------------------------------------------------------
# CLI entry point (prints a PASS token for the sealed receipt)
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    """Run every test in this module and print a PASS token on success."""
    import traceback
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except Exception:
                failures += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    if failures:
        print(f"FAIL: {failures} test(s) failed")
        return 1
    print("ATLAS-283-OK numerical_ops_reference_suite: all tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
