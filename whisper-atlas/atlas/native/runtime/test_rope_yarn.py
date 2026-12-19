"""Tests for RoPE YaRN & NTK-aware frequency scaler (ATLAS3-044)."""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rope_yarn as ry  # noqa: E402


def test_base_inv_freq_values_and_errors():
    freqs = ry.base_inv_freq(8, 10000.0)
    assert len(freqs) == 4
    assert freqs[0] == 1.0
    for i, f in enumerate(freqs):
        assert math.isclose(f, 10000.0 ** (-2.0 * i / 8), rel_tol=1e-12)
    assert all(freqs[i] > freqs[i + 1] for i in range(3))
    for bad_dim in (0, 1, 3, 7, -2):
        with pytest.raises(ry.RopeScalingError):
            ry.base_inv_freq(bad_dim)
    with pytest.raises(ry.RopeScalingError):
        ry.base_inv_freq(8, 0.0)


def test_linear_and_ntk_scaling():
    base = ry.base_inv_freq(16, 10000.0)
    lin = ry.linear_inv_freq(16, 4.0)
    assert all(math.isclose(l / b, 0.25, rel_tol=1e-12) for l, b in zip(lin, base))
    with pytest.raises(ry.RopeScalingError):
        ry.linear_inv_freq(16, 0.5)

    factor, dim = 4.0, 16
    ntk = ry.ntk_aware_inv_freq(dim, factor, 10000.0)
    theta = ry.ntk_aware_theta(10000.0, dim, factor)
    assert math.isclose(theta, 10000.0 * factor ** (dim / (dim - 2.0)), rel_tol=1e-12)
    assert ntk[0] == 1.0
    for i in range(len(ntk)):
        expected = base[i] * factor ** (-2.0 * i / (dim - 2.0))
        assert math.isclose(ntk[i], expected, rel_tol=1e-12)
    # consecutive ratio is constant for NTK
    ratios = [ntk[i + 1] / ntk[i] for i in range(len(ntk) - 1)]
    assert all(math.isclose(r, ratios[0], rel_tol=1e-12) for r in ratios)
    # factor=1 is identity
    ident = ry.ntk_aware_inv_freq(dim, 1.0, 10000.0)
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(ident, base))


def test_yarn_ramp_bounds_and_interpolation():
    dim, factor, base_theta, orig = 128, 4.0, 10000.0, 4096
    low, high = ry.find_correction_range(dim, base_theta, orig, 32.0, 1.0)
    assert 0 <= low < high < dim
    ramp = ry.linear_ramp_factor(low, high, dim // 2)
    assert ramp[0] == 0.0 and ramp[-1] == 1.0
    assert all(0.0 <= r <= 1.0 for r in ramp)
    assert all(ramp[i] <= ramp[i + 1] for i in range(len(ramp) - 1))

    extrap = ry.base_inv_freq(dim, base_theta)
    interp = [f / factor for f in extrap]
    yarn = ry.yarn_inv_freq(dim, factor, base_theta, orig, 32.0, 1.0)
    for e, i, y, r in zip(extrap, interp, yarn, ramp):
        assert math.isclose(y, e * (1 - r) + i * r, rel_tol=1e-12)
        assert i <= y + 1e-15 and y <= e + 1e-15
    # High-frequency dims unchanged, low-frequency dims interpolated
    assert math.isclose(yarn[0], extrap[0], rel_tol=1e-12)
    assert math.isclose(yarn[-1], extrap[-1] / factor, rel_tol=1e-12)

    # factor 1 is identity
    same = ry.yarn_inv_freq(dim, 1.0, base_theta, orig)
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(same, extrap))
    # larger factor compresses low-frequency dims further
    bigger = ry.yarn_inv_freq(dim, 8.0, base_theta, orig)
    assert bigger[-1] < yarn[-1]
    assert math.isclose(bigger[0], extrap[0], rel_tol=1e-12)


def test_yarn_mscale_and_validation():
    assert math.isclose(ry.yarn_mscale(1.0), 1.0)
    assert math.isclose(ry.yarn_mscale(4.0), 0.1 * math.log(4.0) + 1.0)
    with pytest.raises(ry.RopeScalingError):
        ry.yarn_mscale(0.5)
    cfg = ry.RopeScalingConfig(method=ry.METHOD_YARN, factor=4.0,
                               original_max_position=2048)
    assert math.isclose(cfg.mscale, 0.1 * math.log(4.0) + 1.0)
    override = ry.RopeScalingConfig(method=ry.METHOD_YARN, factor=4.0,
                                    attention_factor=1.5)
    assert override.mscale == 1.5
    assert ry.RopeScalingConfig(method=ry.METHOD_LINEAR, factor=4.0).mscale == 1.0


def test_compute_inv_freq_methods_and_dynamic_ntk():
    head_dim = 32
    base = ry.base_inv_freq(head_dim, 10000.0)
    none = ry.compute_inv_freq(ry.RopeScalingConfig(), head_dim)
    assert none == base
    lin = ry.compute_inv_freq(ry.RopeScalingConfig(method=ry.METHOD_LINEAR, factor=2.0), head_dim)
    assert all(math.isclose(a, b / 2.0, rel_tol=1e-12) for a, b in zip(lin, base))
    ntk = ry.compute_inv_freq(ry.RopeScalingConfig(method=ry.METHOD_NTK, factor=2.0), head_dim)
    assert all(math.isclose(a, b, rel_tol=1e-12)
               for a, b in zip(ntk, ry.ntk_aware_inv_freq(head_dim, 2.0)))

    dyn = ry.RopeScalingConfig(method=ry.METHOD_NTK_DYNAMIC, factor=4.0,
                               original_max_position=2048)
    with pytest.raises(ry.RopeScalingError):
        ry.compute_inv_freq(dyn, head_dim)
    within = ry.compute_inv_freq(dyn, head_dim, seq_len=1024)
    assert within == base
    exactly = ry.compute_inv_freq(dyn, head_dim, seq_len=2048)
    assert exactly == base
    beyond = ry.compute_inv_freq(dyn, head_dim, seq_len=4096)
    expected = ry.ntk_aware_inv_freq(head_dim, 2.0, 10000.0)
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(beyond, expected))
    assert ry.dynamic_ntk_factor(1024, 2048) == 1.0
    assert ry.dynamic_ntk_factor(8192, 2048) == 4.0

    yarn = ry.compute_inv_freq(ry.RopeScalingConfig(
        method=ry.METHOD_YARN, factor=4.0, original_max_position=4096), 64)
    assert yarn == ry.yarn_inv_freq(64, 4.0, 10000.0, 4096)


def test_cos_sin_tables():
    inv = ry.base_inv_freq(8, 10000.0)
    cos_t, sin_t = ry.build_cos_sin(inv, range(4), 8)
    assert len(cos_t) == 4 and len(sin_t) == 4
    assert all(len(row) == 8 for row in cos_t)
    # position 0 -> cos 1, sin 0
    assert cos_t[0] == [1.0] * 8 and sin_t[0] == [0.0] * 8
    # split-half duplication
    for p in range(4):
        assert cos_t[p][:4] == cos_t[p][4:]
        assert sin_t[p][:4] == sin_t[p][4:]
        for i in range(4):
            angle = p * inv[i]
            assert math.isclose(cos_t[p][i], math.cos(angle), rel_tol=1e-12)
            assert math.isclose(sin_t[p][i], math.sin(angle), rel_tol=1e-12)
    # mscale scales both tables
    cos_m, sin_m = ry.build_cos_sin(inv, [1], 8, mscale=2.0)
    cos_1, sin_1 = ry.build_cos_sin(inv, [1], 8, mscale=1.0)
    assert math.isclose(cos_m[0][0], 2.0 * cos_1[0][0], rel_tol=1e-12)
    assert math.isclose(sin_m[0][0], 2.0 * sin_1[0][0], rel_tol=1e-12)
    with pytest.raises(ry.RopeScalingError):
        ry.build_cos_sin(inv, [-1], 8)
    with pytest.raises(ry.RopeScalingError):
        ry.build_cos_sin(inv, [0], 8, mscale=0.0)
    with pytest.raises(ry.RopeScalingError):
        ry.build_cos_sin(inv[:2], [0], 8)


def test_apply_rope_formula_norm_and_rotation():
    inv = [1.0, 0.5]
    vec = [1.0, 2.0, 3.0, 4.0]
    out = ry.apply_rope(vec, 1, inv)
    c1, s1 = math.cos(1.0), math.sin(1.0)
    c2, s2 = math.cos(0.5), math.sin(0.5)
    expected = [1 * c1 - 3 * s1, 2 * c2 - 4 * s2,
                3 * c1 + 1 * s1, 4 * c2 + 2 * s2]
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(out, expected))
    # position 0 leaves the vector untouched
    assert ry.apply_rope(vec, 0, inv) == vec
    # rotation preserves L2 norm for mscale=1
    for pos in range(6):
        rotated = ry.apply_rope(vec, pos, inv)
        assert math.isclose(math.hypot(*rotated), math.hypot(*vec), rel_tol=1e-12)
    # applying twice with cumulative angle equals position 2
    twice = ry.apply_rope(ry.apply_rope(vec, 1, inv), 1, inv)
    direct = ry.apply_rope(vec, 2, inv)
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(twice, direct))
    # mscale scales vector by mscale in magnitude
    scaled = ry.apply_rope(vec, 1, inv, mscale=2.0)
    assert math.isclose(math.hypot(*scaled), 2.0 * math.hypot(*vec), rel_tol=1e-12)
    batch = ry.apply_rope_batch([vec, vec], 1, inv)
    assert batch[0] == batch[1] == out
    with pytest.raises(ry.RopeScalingError):
        ry.apply_rope(vec, -1, inv)
    with pytest.raises(ry.RopeScalingError):
        ry.apply_rope([1.0, 2.0, 3.0], 0, inv)


def test_rope_scaler_tables_and_with_method():
    cfg = ry.RopeScalingConfig(method=ry.METHOD_YARN, factor=4.0,
                               original_max_position=4096)
    scaler = ry.RopeScaler(cfg, 64)
    cos_t, sin_t = scaler.table(5)
    assert len(cos_t) == 6 and len(sin_t) == 6
    assert cos_t[0] == [cfg.mscale] * 64
    assert sin_t[0] == [0.0] * 64
    inv = scaler.inv_freq()
    assert inv[0] == 1.0 and inv[-1] < ry.base_inv_freq(64)[-1]

    rotated = scaler.rotate([1.0] * 64, 3)
    assert len(rotated) == 64
    assert math.isclose(math.hypot(*rotated),
                        math.hypot(*([1.0] * 64)) * cfg.mscale, rel_tol=1e-12)
    dyn = scaler.with_method(ry.METHOD_NTK_DYNAMIC, factor=2.0,
                             original_max_position=2048)
    assert dyn.config.method == ry.METHOD_NTK_DYNAMIC
    assert dyn.inv_freq(seq_len=1024) == ry.base_inv_freq(64)
    assert dyn.inv_freq(seq_len=4096) == ry.ntk_aware_inv_freq(64, 2.0)
    with pytest.raises(ry.RopeScalingError):
        scaler.table(-1)


def test_config_from_gguf_and_invalid_configs():
    meta = {
        "qwen3.rope.freq_base": 1000000.0,
        "qwen3.rope.scaling.type": 2,
        "qwen3.rope.scaling.factor": 4.0,
        "qwen3.rope.scaling.original_context_length": 32768,
        "qwen3.rope.scaling.beta_fast": 32.0,
        "qwen3.rope.scaling.beta_low": 1.0,
    }
    cfg = ry.config_from_gguf(meta, "qwen3")
    assert cfg.method == ry.METHOD_YARN and cfg.factor == 4.0
    assert cfg.theta_base == 1000000.0 and cfg.original_max_position == 32768

    linear = ry.config_from_gguf({
        "llama.context_length": 8192,
        "llama.rope.scaling.type": "linear",
        "llama.rope.scaling.factor": 2.0,
    }, "llama")
    assert linear.method == ry.METHOD_LINEAR and linear.factor == 2.0
    assert linear.original_max_position == 8192

    plain = ry.config_from_gguf({}, "llama")
    assert plain.method == ry.METHOD_NONE and plain.factor == 1.0
    with pytest.raises(ry.RopeScalingError):
        ry.config_from_gguf([], "llama")

    for bad in (
        ry.RopeScalingConfig(method="bogus"),
        ry.RopeScalingConfig(factor=0.5),
        ry.RopeScalingConfig(factor=float("nan")),
        ry.RopeScalingConfig(original_max_position=0),
        ry.RopeScalingConfig(theta_base=-1.0),
        ry.RopeScalingConfig(beta_low=4.0, beta_fast=2.0),
        ry.RopeScalingConfig(attention_factor=0.0),
    ):
        with pytest.raises(ry.RopeScalingError):
            bad.validate()

    assert ry.find_correction_range(64, 10000.0, 4096)[0] >= 0
    with pytest.raises(ry.RopeScalingError):
        ry.find_correction_dim(0, 64, 10000.0, 4096)
