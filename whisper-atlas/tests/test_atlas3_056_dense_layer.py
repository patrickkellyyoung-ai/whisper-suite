"""Tests for ATLAS3-056-R2: single-layer dense Transformer block executor."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import atlas.native.runtime.dense_layer as DL  # noqa: E402
from atlas.native.runtime.dense_layer import (  # noqa: E402
    DenseLayerError,
    KVCache,
    LAYER_OP_SEQUENCE,
    LayerExecutor,
    LayerPlan,
    LayerWeights,
    TransformerConfig,
    apply_rope,
    dense_layer_forward,
    gqa_attention,
    plan_layer_step,
    rmsnorm,
    rope_tables,
    silu,
)


def small_config(**over):
    base = dict(hidden_size=8, n_heads=2, n_kv_heads=1, head_dim=4, intermediate_size=6)
    base.update(over)
    return TransformerConfig(**base)


def gqa_config():
    return TransformerConfig(hidden_size=8, n_heads=4, n_kv_heads=2, head_dim=2,
                             intermediate_size=4)


def naive_rmsnorm(x, g, eps):
    x = np.asarray(x, dtype=np.float64)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * np.asarray(g, dtype=np.float64)


def naive_forward(x, W, cfg, past_k=None, past_v=None, positions=None):
    """Independent float64 loop reference for the dense block."""
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    D, hd = cfg.hidden_size, cfg.head_dim
    nh, nkv = cfg.n_heads, cfg.n_kv_heads
    half = hd // 2

    def rope(v, pos):
        out = np.zeros_like(v)
        for t in range(T):
            for i in range(half):
                ang = pos[t] * (cfg.rope_theta ** (-2.0 * i / hd))
                c, s = math.cos(ang), math.sin(ang)
                a, b = v[t, :, i], v[t, :, i + half]
                out[t, :, i] = a * c - b * s
                out[t, :, i + half] = a * s + b * c
        return out

    h = naive_rmsnorm(x, W.attn_norm, cfg.eps)
    q = (h @ W.wq.astype(np.float64).T).reshape(T, nh, hd)
    k = (h @ W.wk.astype(np.float64).T).reshape(T, nkv, hd)
    v = (h @ W.wv.astype(np.float64).T).reshape(T, nkv, hd)
    pos = np.arange(T) if positions is None else np.asarray(positions)
    q = rope(q, pos)
    k = rope(k, pos)
    P = 0 if past_k is None else past_k.shape[0]
    k_all = np.concatenate([np.asarray(past_k, dtype=np.float64), k], axis=0) if P else k
    v_all = np.concatenate([np.asarray(past_v, dtype=np.float64), v], axis=0) if P else v
    group = nh // nkv
    attn_rows = np.zeros((T, nh, hd))
    for t in range(T):
        for hh in range(nh):
            kvh = hh // group
            scores = [float(q[t, hh] @ k_all[s, kvh]) / math.sqrt(hd) for s in range(k_all.shape[0])]
            for s in range(k_all.shape[0]):
                if s > P + t:
                    scores[s] = -1e30
            m = max(scores)
            ex = [math.exp(sc - m) for sc in scores]
            tot = sum(ex)
            probs = [e / tot for e in ex]
            attn_rows[t, hh] = sum(probs[s] * v_all[s, kvh] for s in range(len(probs)))
    s1 = x + attn_rows.reshape(T, D) @ W.wo.astype(np.float64).T
    h2 = naive_rmsnorm(s1, W.ffn_norm, cfg.eps)
    gate = h2 @ W.w_gate.astype(np.float64).T
    up = h2 @ W.w_up.astype(np.float64).T
    act = gate / (1.0 + np.exp(-gate))
    out = s1 + (act * up) @ W.w_down.astype(np.float64).T
    return out, k, v


# ---- config & weights ---------------------------------------------------------

def test_config_valid_and_derived_dims():
    cfg = small_config()
    assert cfg.q_dim == 8 and cfg.kv_dim == 4 and cfg.kv_groups == 2


@pytest.mark.parametrize("over", [
    {"hidden_size": 7},
    {"n_heads": 3, "n_kv_heads": 2, "head_dim": 2, "hidden_size": 6},  # 3 % 2 != 0
    {"head_dim": 3, "hidden_size": 6},   # odd head_dim
    {"eps": 0.0},
    {"eps": float("nan")},
    {"rope_theta": -1.0},
    {"n_heads": 0},
    {"n_heads": True},
    {"hidden_size": 8.0},
])
def test_config_rejects_invalid_values(over):
    with pytest.raises(DenseLayerError):
        small_config(**over)


def test_random_init_shapes_dtype_and_determinism():
    cfg = small_config()
    w1 = LayerWeights.random_init(cfg, seed=3)
    w2 = LayerWeights.random_init(cfg, seed=3)
    w1.validate_for(cfg)
    for name in ("attn_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w_gate", "w_up", "w_down"):
        a, b = getattr(w1, name), getattr(w2, name)
        assert a.dtype == np.float32 and np.all(np.isfinite(a))
        assert np.array_equal(a, b)


def test_weight_shape_dtype_and_finite_validation():
    cfg = small_config()
    good = LayerWeights.random_init(cfg, seed=1)
    with pytest.raises(DenseLayerError):
        LayerWeights(**{**good.__dict__, "wq": np.zeros((7, 8), dtype=np.float32)}).validate_for(cfg)
    with pytest.raises(DenseLayerError):
        bad = good.__dict__.copy()
        bad["wo"] = np.zeros((8, 8), dtype=np.float64)
        LayerWeights(**bad)
    with pytest.raises(DenseLayerError):
        nan_w = good.w_gate.copy()
        nan_w[0, 0] = np.nan
        LayerWeights(**{**good.__dict__, "w_gate": nan_w})


# ---- primitive ops ------------------------------------------------------------

def test_rmsnorm_matches_formula_and_weight():
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    w = np.array([1.0, 0.5, 2.0, 1.0], dtype=np.float32)
    got = rmsnorm(x, w, 1e-5)
    want = x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-5) * w
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    assert got.dtype == np.float32
    with pytest.raises(DenseLayerError):
        rmsnorm(x, np.ones(3, dtype=np.float32), 1e-5)


def test_silu_values_and_saturation_behaviour():
    x = np.array([0.0, 1.0, -1.0, 20.0], dtype=np.float32)
    got = silu(x)
    assert got[0] == pytest.approx(0.0)
    assert got[1] == pytest.approx(1.0 / (1.0 + math.exp(-1.0)))
    assert got[2] == pytest.approx(-1.0 / (1.0 + math.exp(1.0)))
    assert got[3] == pytest.approx(20.0, rel=1e-7)


def test_rope_position_zero_is_identity():
    x = np.random.default_rng(0).standard_normal((2, 3, 4)).astype(np.float32)
    out = apply_rope(x, np.array([0, 0]), 4, 10000.0)
    np.testing.assert_allclose(out, x, atol=1e-6)


def test_rope_preserves_norm_and_relative_dot_property():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 2, 6)).astype(np.float32)
    pos = np.array([0, 4, 9])
    out = apply_rope(x, pos, 6, 10000.0)
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-5)
    # relative position property: dot(R(m)q, R(n)k) == dot(q, R(n-m)k)
    q = rng.standard_normal((1, 1, 6)).astype(np.float32)
    k = rng.standard_normal((1, 1, 6)).astype(np.float32)
    left = np.sum(apply_rope(q, np.array([3]), 6, 10000.0) * apply_rope(k, np.array([7]), 6, 10000.0))
    right = np.sum(q * apply_rope(k, np.array([4]), 6, 10000.0))
    assert float(left) == pytest.approx(float(right), rel=1e-4, abs=1e-5)


def test_rope_tables_and_apply_rope_validation():
    cos, sin = rope_tables(np.array([0, 1]), 4, 10000.0)
    assert cos.shape == (2, 2) and sin.shape == (2, 2)
    assert cos[0].tolist() == [1.0, 1.0]
    assert sin[0].tolist() == [0.0, 0.0]
    with pytest.raises(DenseLayerError):
        rope_tables(np.array([0]), 3, 10000.0)
    with pytest.raises(DenseLayerError):
        rope_tables(np.array([-1]), 4, 10000.0)
    with pytest.raises(DenseLayerError):
        rope_tables(np.array([], dtype=int), 4, 10000.0)
    with pytest.raises(DenseLayerError):
        apply_rope(np.zeros((2, 1, 4), dtype=np.float32), np.array([0]), 4, 10000.0)
    with pytest.raises(DenseLayerError):
        apply_rope(np.zeros((1, 1, 3), dtype=np.float32), np.array([0]), 4, 10000.0)


# ---- KV cache -----------------------------------------------------------------

def test_kv_cache_append_slice_remaining_and_reset():
    cfg = small_config()
    cache = KVCache(cfg, max_seq=4)
    assert cache.length == 0 and cache.remaining() == 4
    k = np.ones((2, cfg.n_kv_heads, cfg.head_dim), dtype=np.float32)
    v = np.full_like(k, 2.0)
    cache.append(k, v)
    assert cache.length == 2 and cache.remaining() == 2
    assert np.all(cache.keys() == 1.0) and np.all(cache.values() == 2.0)
    cache.append(k[:1], v[:1])
    assert cache.length == 3
    cache.reset()
    assert cache.length == 0 and cache.remaining() == 4


def test_kv_cache_rejects_overflow_and_bad_shapes():
    cfg = small_config()
    cache = KVCache(cfg, max_seq=2)
    k = np.zeros((2, cfg.n_kv_heads, cfg.head_dim), dtype=np.float32)
    cache.append(k, k.copy())
    with pytest.raises(DenseLayerError, match="overflow"):
        cache.append(k[:1], k[:1].copy())
    assert cache.length == 2
    bad = KVCache(cfg, max_seq=4)
    with pytest.raises(DenseLayerError):
        bad.append(np.zeros((1, 2, 4), dtype=np.float32), np.zeros((1, 2, 4), dtype=np.float32))
    with pytest.raises(DenseLayerError):
        bad.append(np.zeros((1, 1, 4), dtype=np.float32), np.zeros((2, 1, 4), dtype=np.float32))
    with pytest.raises(DenseLayerError):
        KVCache(cfg, max_seq=0)


def test_kv_cache_layout_mismatch_is_reported():
    cfg = small_config()
    other = gqa_config()
    cache = KVCache(cfg, max_seq=8)
    assert cache.matches(other) is False
    assert cache.matches(cfg) is True


# ---- attention ---------------------------------------------------------------

def test_gqa_attention_single_key_copies_value_to_all_heads():
    cfg = gqa_config()  # nh=4, nkv=2, hd=2
    q = np.zeros((1, cfg.n_heads, cfg.head_dim), dtype=np.float32)
    kv0 = np.array([1.0, 2.0], dtype=np.float32)
    kv1 = np.array([-3.0, 4.0], dtype=np.float32)
    k = np.stack([kv0, kv1]).reshape(1, 2, 2).astype(np.float32)
    v = np.stack([np.array([10.0, 20.0]), np.array([-30.0, 40.0])]).reshape(1, 2, 2).astype(np.float32)
    out = gqa_attention(q, k, v, cfg, past_len=0)
    # heads 0,1 share kv head 0; heads 2,3 share kv head 1
    assert out.shape == (1, 8)
    np.testing.assert_allclose(out[0, :4], [10.0, 20.0, 10.0, 20.0])
    np.testing.assert_allclose(out[0, 4:], [-30.0, 40.0, -30.0, 40.0])


def test_causal_attention_rows_only_attend_past_and_self():
    cfg = gqa_config()
    q = np.zeros((2, cfg.n_heads, cfg.head_dim), dtype=np.float32)
    k = np.zeros((2, 2, 2), dtype=np.float32)
    v = np.zeros((2, 2, 2), dtype=np.float32)
    v[0] = 1.0  # key 0 value = 1
    v[1] = 5.0  # key 1 value = 5
    out = gqa_attention(q, k, v, cfg, past_len=0).reshape(2, cfg.n_heads, cfg.head_dim)
    # token 0 sees only key 0 -> value 1; token 1 sees both equally -> (1 + 5) / 2 = 3
    np.testing.assert_allclose(out[0], 1.0, atol=1e-6)
    np.testing.assert_allclose(out[1], 3.0, atol=1e-6)
    # changing a masked future key must not change token 0's output
    v2 = v.copy()
    v2[1] = 100.0
    out2 = gqa_attention(q, k, v2, cfg, past_len=0).reshape(2, cfg.n_heads, cfg.head_dim)
    np.testing.assert_allclose(out2[0], out[0], atol=1e-6)
    assert out2[1, 0, 0] == pytest.approx((1.0 + 100.0) / 2.0)


def test_gqa_attention_with_past_len():
    cfg = gqa_config()
    q = np.zeros((1, cfg.n_heads, cfg.head_dim), dtype=np.float32)
    k_all = np.zeros((3, 2, 2), dtype=np.float32)
    v_all = np.zeros((3, 2, 2), dtype=np.float32)
    v_all[0] = 2.0
    v_all[1] = 4.0
    v_all[2] = 6.0
    out = gqa_attention(q, k_all, v_all, cfg, past_len=2).reshape(1, cfg.n_heads, cfg.head_dim)
    np.testing.assert_allclose(out[0], 4.0, atol=1e-6)  # mean(2, 4, 6)
    with pytest.raises(DenseLayerError):
        gqa_attention(q, k_all[:2], v_all[:2], cfg, past_len=2)


# ---- full block ---------------------------------------------------------------

def test_dense_layer_forward_matches_independent_reference():
    cfg = small_config()
    W = LayerWeights.random_init(cfg, seed=5)
    rng = np.random.default_rng(6)
    x = (rng.standard_normal((3, cfg.hidden_size)) * 0.5).astype(np.float32)
    got = dense_layer_forward(x, W, cfg)
    want, _, _ = naive_forward(x, W, cfg)
    assert got.shape == (3, cfg.hidden_size) and got.dtype == np.float32
    np.testing.assert_allclose(got, want, rtol=5e-4, atol=5e-4)


def test_prefill_then_decode_matches_full_forward():
    cfg = gqa_config()
    W = LayerWeights.random_init(cfg, seed=8)
    rng = np.random.default_rng(9)
    x = (rng.standard_normal((6, cfg.hidden_size)) * 0.4).astype(np.float32)
    full = dense_layer_forward(x, W, cfg)
    cache = KVCache(cfg, max_seq=16)
    pre = dense_layer_forward(x[:4], W, cfg, cache=cache)
    np.testing.assert_allclose(pre, full[:4], rtol=1e-5, atol=1e-5)
    tok4 = dense_layer_forward(x[4:5], W, cfg, cache=cache)
    tok5 = dense_layer_forward(x[5:6], W, cfg, cache=cache)
    assert cache.length == 6
    np.testing.assert_allclose(tok4, full[4:5], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tok5, full[5:6], rtol=1e-5, atol=1e-5)


def test_decode_with_explicit_positions_matches_contiguous():
    cfg = small_config()
    W = LayerWeights.random_init(cfg, seed=11)
    x = np.random.default_rng(12).standard_normal((4, cfg.hidden_size)).astype(np.float32)
    full = dense_layer_forward(x, W, cfg)
    cache_a = KVCache(cfg, max_seq=8)
    dense_layer_forward(x[:2], W, cfg, cache=cache_a)
    b = dense_layer_forward(x[2:4], W, cfg, cache=cache_a, positions=np.array([2, 3]))
    np.testing.assert_allclose(b, full[2:4], rtol=1e-5, atol=1e-5)


def test_forward_does_not_mutate_x_and_cache_not_updated_on_error():
    cfg = small_config()
    W = LayerWeights.random_init(cfg, seed=2)
    cache = KVCache(cfg, max_seq=4)
    x = np.ones((2, cfg.hidden_size), dtype=np.float32)
    x_before = x.copy()
    dense_layer_forward(x, W, cfg, cache=cache)
    np.testing.assert_array_equal(x, x_before)
    assert cache.length == 2
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(DenseLayerError):
        dense_layer_forward(bad, W, cfg, cache=cache)
    assert cache.length == 2  # unchanged
    with pytest.raises(DenseLayerError, match="overflow"):
        dense_layer_forward(np.ones((3, cfg.hidden_size), dtype=np.float32), W, cfg, cache=cache)
    assert cache.length == 2


def test_forward_input_and_config_validation():
    cfg = small_config()
    W = LayerWeights.random_init(cfg, seed=2)
    x = np.ones((2, cfg.hidden_size), dtype=np.float32)
    with pytest.raises(DenseLayerError):
        dense_layer_forward(x[:, :7], W, cfg)
    with pytest.raises(DenseLayerError):
        dense_layer_forward(np.ones((cfg.hidden_size,), dtype=np.float32), W, cfg)
    with pytest.raises(DenseLayerError):
        dense_layer_forward(np.empty((0, cfg.hidden_size), dtype=np.float32), W, cfg)
    with pytest.raises(DenseLayerError):
        dense_layer_forward(x, W, cfg, cache=KVCache(gqa_config(), max_seq=4))
    with pytest.raises(DenseLayerError):
        dense_layer_forward(x, W, cfg, positions=np.array([0]))
    with pytest.raises(DenseLayerError):
        dense_layer_forward(x, W, cfg, positions=np.array([0.5, 1.5]))
    with pytest.raises(DenseLayerError):
        dense_layer_forward(x, W, cfg, positions=np.array([-1, 0]))
    with pytest.raises(DenseLayerError):
        dense_layer_forward(x, object(), cfg)


def test_forward_determinism():
    cfg = small_config()
    W = LayerWeights.random_init(cfg, seed=4)
    x = np.random.default_rng(4).standard_normal((3, cfg.hidden_size)).astype(np.float32)
    np.testing.assert_array_equal(dense_layer_forward(x, W, cfg), dense_layer_forward(x, W, cfg))


# ---- layer plan ---------------------------------------------------------------

def test_plan_op_sequence_and_zero_sync_guarantees():
    cfg = small_config()
    plan = plan_layer_step(cfg, tokens=3, cache_len=5)
    assert isinstance(plan, LayerPlan)
    assert tuple(op.name for op in plan.ops) == LAYER_OP_SEQUENCE
    assert plan.submissions == 1
    assert plan.host_syncs == 0
    assert plan.final_readback == "out"
    assert plan.tokens == 3 and plan.cache_len == 5
    assert plan.ops[-1].writes == ("out",)
    assert all("out" not in op.reads for op in plan.ops)


def test_plan_buffers_form_a_valid_dataflow_chain():
    cfg = small_config()
    plan = plan_layer_step(cfg, tokens=2, cache_len=0)
    available = {"x", "attn_norm", "wq", "wk", "wv", "wo", "ffn_norm",
                 "w_gate", "w_up", "w_down", "kv_cache_k", "kv_cache_v"}
    for op in plan.ops:
        for name in op.reads:
            assert name in available, f"{op.name} reads {name} before it is written"
        available.update(op.writes)
    assert "out" in available
    assert all(len(op.writes) >= 1 for op in plan.ops)


def test_plan_attention_and_rope_params():
    cfg = small_config()
    plan = plan_layer_step(cfg, tokens=4, cache_len=10)
    by_name = {op.name: op for op in plan.ops}
    attn = by_name["gqa_attention"].params
    assert attn["causal"] is True
    assert attn["tokens"] == 4 and attn["past_len"] == 10 and attn["total_kv"] == 14
    assert attn["scale"] == pytest.approx(1.0 / math.sqrt(cfg.head_dim))
    rope = by_name["rope"].params
    assert rope["positions_start"] == 10 and rope["theta"] == cfg.rope_theta
    assert rope["convention"] == "neox_split_half"
    assert by_name["kv_append"].params["offset"] == 10


def test_plan_to_dict_is_json_serialisable_and_validates_args():
    cfg = small_config()
    data = plan_layer_step(cfg, 2, 1).to_dict()
    encoded = json.dumps(data)
    parsed = json.loads(encoded)
    assert parsed["submissions"] == 1 and parsed["host_syncs"] == 0
    assert [op["name"] for op in parsed["ops"]] == list(LAYER_OP_SEQUENCE)
    with pytest.raises(DenseLayerError):
        plan_layer_step(cfg, 0, 0)
    with pytest.raises(DenseLayerError):
        plan_layer_step(cfg, 2, -1)
    with pytest.raises(DenseLayerError):
        plan_layer_step("not-a-config", 2, 0)


# ---- executor -----------------------------------------------------------------

def test_executor_matches_forward_and_tracks_zero_sync_stats():
    cfg = small_config()
    W = LayerWeights.random_init(cfg, seed=13)
    rng = np.random.default_rng(14)
    x1 = (rng.standard_normal((3, cfg.hidden_size)) * 0.5).astype(np.float32)
    x2 = (rng.standard_normal((1, cfg.hidden_size)) * 0.5).astype(np.float32)

    execr = LayerExecutor(cfg, W, max_seq=16)
    out1 = execr.step(x1)
    out2 = execr.step(x2)

    ref_cache = KVCache(cfg, max_seq=16)
    ref1 = dense_layer_forward(x1, W, cfg, cache=ref_cache)
    ref2 = dense_layer_forward(x2, W, cfg, cache=ref_cache)
    np.testing.assert_allclose(out1, ref1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out2, ref2, rtol=1e-6, atol=1e-6)

    stats = execr.stats()
    assert stats == {
        "steps": 2, "tokens": 4, "submissions": 2, "host_syncs": 0, "cache_len": 4,
    }
    assert execr.cache_len == 4


def test_executor_reset_cache_keeps_stats():
    cfg = small_config()
    W = LayerWeights.random_init(cfg, seed=1)
    execr = LayerExecutor(cfg, W, max_seq=8)
    x = np.ones((2, cfg.hidden_size), dtype=np.float32)
    first = execr.step(x)
    execr.reset_cache()
    assert execr.cache_len == 0
    second = execr.step(x)
    np.testing.assert_allclose(first, second, rtol=1e-6, atol=1e-6)
    assert execr.stats()["steps"] == 2 and execr.stats()["tokens"] == 4


def test_executor_injected_runner_receives_one_plan_per_step():
    cfg = small_config()
    W = LayerWeights.random_init(cfg, seed=3)
    inner = DL.CpuRunner(cfg, W)
    calls = []

    class RecordingRunner:
        def run(self, plan, x, positions, cache):
            calls.append((plan.tokens, plan.cache_len, plan.submissions, plan.host_syncs))
            return inner.run(plan, x, positions, cache)

    execr = LayerExecutor(cfg, W, max_seq=8, runner=RecordingRunner())
    execr.step(np.ones((2, cfg.hidden_size), dtype=np.float32))
    execr.step(np.ones((1, cfg.hidden_size), dtype=np.float32))
    assert calls == [(2, 0, 1, 0), (1, 2, 1, 0)]
    assert execr.stats()["host_syncs"] == 0


def test_executor_rejects_bad_runner_output_and_bad_inputs():
    cfg = small_config()
    W = LayerWeights.random_init(cfg, seed=3)

    class BadRunner:
        def run(self, plan, x, positions, cache):
            return np.zeros((1, cfg.hidden_size), dtype=np.float32)

    execr = LayerExecutor(cfg, W, max_seq=8, runner=BadRunner())
    with pytest.raises(DenseLayerError, match="runner returned invalid output"):
        execr.step(np.ones((2, cfg.hidden_size), dtype=np.float32))

    good = LayerExecutor(cfg, W, max_seq=2)
    with pytest.raises(DenseLayerError):
        good.step(np.ones((3, cfg.hidden_size), dtype=np.float32))
    with pytest.raises(DenseLayerError):
        good.step(np.ones((1, cfg.hidden_size + 1), dtype=np.float32))
    with pytest.raises(DenseLayerError):
        good.step(np.ones((0, cfg.hidden_size), dtype=np.float32))
    with pytest.raises(DenseLayerError):
        LayerExecutor(cfg, W, cache=KVCache(gqa_config(), max_seq=4))
    with pytest.raises(DenseLayerError):
        LayerExecutor("not-config", W)


def test_cpu_runner_rejects_mismatched_plan():
    cfg = small_config()
    W = LayerWeights.random_init(cfg, seed=4)
    runner = DL.CpuRunner(cfg, W)
    cache = KVCache(cfg, max_seq=8)
    plan = plan_layer_step(cfg, tokens=2, cache_len=0)
    bad = LayerPlan(ops=plan.ops[:-1], tokens=2, cache_len=0, config=cfg)
    with pytest.raises(DenseLayerError):
        runner.run(bad, np.ones((2, cfg.hidden_size), dtype=np.float32), None, cache)
    with pytest.raises(DenseLayerError):
        runner.run(plan_layer_step(cfg, 2, 1), np.ones((2, cfg.hidden_size), dtype=np.float32), None, cache)
    with pytest.raises(DenseLayerError):
        runner.run(plan_layer_step(cfg, 3, 0), np.ones((2, cfg.hidden_size), dtype=np.float32), None, cache)


def test_module_is_self_contained_no_external_runtime_references():
    src = Path(DL.__file__).read_text(encoding="utf-8").lower()
    assert "llama.cpp" not in src
    assert "llama-server" not in src
    assert "llama_cpp" not in src
    # only the test-runner main() may import subprocess
    assert src.count("import subprocess") == 1


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-056-R2 PASS")
    raise SystemExit(code)
