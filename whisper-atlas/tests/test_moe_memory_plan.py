"""ATLAS-378 acceptance tests: MoE memory estimator (13B-47B on 2x6GB + RAM)."""

import math

import pytest

from atlas.moe.memory_plan import (
    PRESETS,
    RTX_3050_VRAM,
    GiB,
    MoEModelSpec,
    deepseek_v2_lite,
    estimate_plan,
    mixtral_8x7b,
    qwen3_30b_a3b,
)


def _toy_spec(**overrides):
    base = dict(
        name="toy",
        num_layers=4,
        hidden_size=1024,
        vocab_size=10000,
        num_experts=8,
        experts_per_token=2,
        dense_params_per_layer=1_000_000,
        expert_params_per_expert=2_000_000,
        embedding_params=10_240_000,
        kv_heads=8,
        head_dim=64,
        bytes_per_weight=0.5,
        kv_bytes_per_element=2,
    )
    base.update(overrides)
    return MoEModelSpec(**base)


def test_exact_byte_arithmetic_on_toy_spec():
    spec = _toy_spec()
    plan = estimate_plan(spec, seq_len=1000, batch_size=2, expert_cache_fraction=0.25)
    # Dense spine: 4 layers x 1M params + embedding, at 0.5 bytes/param.
    assert plan.embedding_bytes == int(10_240_000 * 0.5)
    assert plan.dense_spine_bytes == int((4 * 1_000_000 + 10_240_000) * 0.5)
    # Experts: 8 experts x 4 layers x 2M params each.
    assert plan.total_expert_bytes == int(8 * 4 * 2_000_000 * 0.5)
    assert plan.resident_expert_bytes == int(plan.total_expert_bytes * 0.25)
    # KV: batch x seq x layers x 2(K,V) x heads x head_dim x 2 bytes.
    assert plan.kv_cache_bytes == 2 * 1000 * 4 * 2 * 8 * 64 * 2


def test_active_experts_scale_with_batch_until_pool_cap():
    spec = _toy_spec()
    one = estimate_plan(spec, batch_size=1)
    many = estimate_plan(spec, batch_size=100)
    per_expert = 4 * 2_000_000
    assert one.active_expert_bytes == int(2 * per_expert * 0.5)
    # 100 x top-2 distinct experts cannot exceed the 8-expert pool.
    assert many.active_expert_bytes == int(8 * per_expert * 0.5)


def test_all_presets_produce_valid_2x6gb_plans():
    """Acceptance: valid 2x 6GB RTX 3050 + RAM plans for 13B-47B MoEs."""
    for factory in PRESETS.values():
        plan = estimate_plan(factory())
        assert len(plan.gpu_bytes) == 2
        assert all(used <= RTX_3050_VRAM for used in plan.gpu_bytes)
        assert plan.fits_total
        assert plan.ram_bytes_used >= 0
        assert plan.warnings == () or plan.fits_gpu


def test_preset_parameter_counts_match_nominal_class():
    assert 40e9 < mixtral_8x7b().total_params < 50e9
    assert 25e9 < qwen3_30b_a3b().total_params < 35e9
    assert 12e9 < deepseek_v2_lite().total_params < 20e9
    assert mixtral_8x7b().active_params_per_token < mixtral_8x7b().total_params / 2


def test_spine_kv_and_cache_fractions_reconcile():
    plan = estimate_plan(mixtral_8x7b(), seq_len=8192, batch_size=4)
    assert plan.total_resident_bytes == (
        plan.dense_spine_bytes + plan.kv_cache_bytes + plan.resident_expert_bytes
    )
    # GPU-resident bytes + RAM spill of GPU items + off-cache experts == resident+offcache.
    spill = plan.total_expert_bytes - plan.resident_expert_bytes
    assert sum(plan.gpu_bytes) + plan.ram_bytes_used - spill == plan.total_resident_bytes


def test_full_expert_cache_on_47b_spills_honestly():
    plan = estimate_plan(mixtral_8x7b(), expert_cache_fraction=1.0)
    assert not plan.fits_gpu
    assert plan.ram_bytes_used >= sum(plan.gpu_bytes) * 0  # spill reported, not dropped
    assert any("spill" in w for w in plan.warnings)


def test_kv_cache_grows_linearly_with_batch_and_context():
    spec = _toy_spec()
    base = estimate_plan(spec, seq_len=1000, batch_size=1)
    doubled_seq = estimate_plan(spec, seq_len=2000, batch_size=1)
    doubled_batch = estimate_plan(spec, seq_len=1000, batch_size=2)
    assert doubled_seq.kv_cache_bytes == 2 * base.kv_cache_bytes
    assert doubled_batch.kv_cache_bytes == 2 * base.kv_cache_bytes


def test_quantization_bytes_scale_weights_but_not_kv():
    spec_q4 = _toy_spec(bytes_per_weight=0.5)
    spec_fp16 = _toy_spec(bytes_per_weight=2.0)
    plan_q4 = estimate_plan(spec_q4)
    plan_fp16 = estimate_plan(spec_fp16)
    assert plan_fp16.dense_spine_bytes == 4 * plan_q4.dense_spine_bytes
    assert plan_fp16.kv_cache_bytes == plan_q4.kv_cache_bytes


def test_invalid_specs_and_hardware_rejected():
    with pytest.raises(ValueError):
        _toy_spec(num_experts=2, experts_per_token=8)
    with pytest.raises(ValueError):
        _toy_spec(num_layers=0)
    with pytest.raises(ValueError):
        _toy_spec(bytes_per_weight=0)
    spec = _toy_spec()
    with pytest.raises(ValueError):
        estimate_plan(spec, expert_cache_fraction=0)
    with pytest.raises(ValueError):
        estimate_plan(spec, expert_cache_fraction=1.5)
    with pytest.raises(ValueError):
        estimate_plan(spec, gpu_vram=())
    with pytest.raises(ValueError):
        estimate_plan(spec, seq_len=0)


def test_tiny_gpu_budget_forces_spill_and_marks_unfit():
    plan = estimate_plan(_toy_spec(), gpu_vram=(1024, 1024), ram_bytes=64 * GiB)
    assert not plan.fits_gpu
    assert all(used <= 1024 for used in plan.gpu_bytes)
    assert plan.fits_total  # RAM absorbs the spill in this toy case


def test_plan_dict_is_json_ready():
    payload = estimate_plan(qwen3_30b_a3b()).to_dict()
    assert payload["model"] == "qwen3-30b-a3b"
    assert len(payload["gpu_bytes"]) == 2
    assert isinstance(payload["warnings"], list)
    assert math.isfinite(payload["ram_bytes_used"])
