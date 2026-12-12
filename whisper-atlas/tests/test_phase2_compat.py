"""ATLAS-399 acceptance tests: Phase 2 compatibility checker."""

from pathlib import Path

import pytest

from atlas.arch.gguf_config import config_from_metadata
from atlas.arch.phase2_compat import (
    STATUS_PARTIAL,
    STATUS_SUPPORTED,
    STATUS_UNSUPPORTED,
    SUPPORTED_ARCHITECTURES,
    SUPPORTED_TYPES,
    TensorInfo,
    classify_file,
    classify_tensors,
)

WS = Path(__file__).resolve().parent.parent
FIXTURES = WS / "fixtures" / "golden_llama_tiny"


def _hp(**overrides):
    meta = {
        "general.architecture": "llama",
        "llama.context_length": 8192,
        "llama.embedding_length": 4096,
        "llama.block_count": 32,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 8,
    }
    meta.update(overrides)
    return config_from_metadata(meta)


def test_real_fixtures_classify_supported():
    for name in ("model_f32.gguf", "model_q8_0.gguf"):
        report = classify_file(FIXTURES / name)
        assert report.status == STATUS_SUPPORTED, report.reasons
        assert report.supported and report.runnable
        assert report.architecture == "llama"
        assert report.tensor_count == 21
        assert report.estimated_weight_bytes > 0


def test_breakdown_accounts_every_tensor():
    report = classify_file(FIXTURES / "model_f32.gguf")
    counted = sum(sum(bucket.values()) for bucket in report.breakdown.values())
    assert counted == report.tensor_count
    assert set(report.breakdown) <= {"spine", "expert"}


def test_corrupt_fixtures_classify_unsupported_without_raising():
    for name in ("bad_magic.gguf", "truncated.gguf"):
        report = classify_file(FIXTURES / "corrupt" / name)
        assert report.status == STATUS_UNSUPPORTED
        assert not report.runnable
        assert report.reasons


def test_missing_file_classifies_unsupported():
    report = classify_file(FIXTURES / "does-not-exist.gguf")
    assert report.status == STATUS_UNSUPPORTED


def test_unknown_architecture_is_unsupported():
    hp = _hp(**{"general.architecture": "made-up-arch"})
    report = classify_tensors(hp, [TensorInfo("blk.0.attn_q.weight", (64, 64), 0, 0)])
    assert report.status == STATUS_UNSUPPORTED
    assert any("made-up-arch" in r for r in report.reasons)


def test_unsupported_spine_dtype_is_unsupported():
    tensors = [TensorInfo("blk.0.attn_q.weight", (64, 64), 999, 0)]
    report = classify_tensors(_hp(), tensors)
    assert report.status == STATUS_UNSUPPORTED
    assert any("spine" in r for r in report.reasons)


def test_unsupported_expert_dtype_only_is_partial():
    tensors = [
        TensorInfo("blk.0.attn_q.weight", (64, 64), 0, 0),
        TensorInfo("blk.0.ffn_gate_exps.weight", (64, 64), 999, 0),
    ]
    hp = _hp(**{"llama.expert_count": 8, "llama.expert_used_count": 2})
    report = classify_tensors(hp, tensors)
    assert report.status == STATUS_PARTIAL
    assert report.runnable and not report.supported


def test_moe_with_supported_types_is_partial_offload():
    hp = _hp(**{"general.architecture": "deepseek2",
                "deepseek2.context_length": 163840,
                "deepseek2.expert_count": 64,
                "deepseek2.expert_used_count": 6})
    # deepseek2-prefixed core keys are absent; generic hyperparams still come
    # from the llama keys in _hp, so supply the arch-prefixed set instead.
    hp = config_from_metadata({
        "general.architecture": "deepseek2",
        "deepseek2.context_length": 163840,
        "deepseek2.embedding_length": 2048,
        "deepseek2.block_count": 27,
        "deepseek2.attention.head_count": 16,
        "deepseek2.expert_count": 64,
        "deepseek2.expert_used_count": 6,
    })
    report = classify_tensors(hp, [TensorInfo("blk.0.ffn_gate_exps.weight", (128, 128), 8, 0)])
    assert report.status == STATUS_PARTIAL
    assert hp.is_moe


def test_missing_core_hyperparams_is_unsupported():
    hp = config_from_metadata({"general.architecture": "llama", "llama.block_count": 4})
    report = classify_tensors(hp, [TensorInfo("token_embd.weight", (32000, 4096), 0, 0)])
    assert report.status == STATUS_UNSUPPORTED
    assert any("missing core" in r for r in report.reasons)


def test_every_declared_supported_arch_is_classifiable():
    for arch in SUPPORTED_ARCHITECTURES:
        hp = config_from_metadata({
            "general.architecture": arch,
            f"{arch}.context_length": 4096,
            f"{arch}.embedding_length": 1024,
            f"{arch}.block_count": 8,
            f"{arch}.attention.head_count": 16,
        })
        report = classify_tensors(hp, [TensorInfo("token_embd.weight", (100, 1024), 0, 0)])
        assert report.status == STATUS_SUPPORTED, (arch, report.reasons)


def test_supported_type_table_is_the_documented_set():
    assert "Q4_K" in SUPPORTED_TYPES and "F32" in SUPPORTED_TYPES
    assert "TQ1_0" not in SUPPORTED_TYPES


def test_estimated_bytes_scale_with_bytes_per_weight():
    tensors = [TensorInfo("w", (1000, 1000), 0, 0)]
    half = classify_tensors(_hp(), tensors, bytes_per_weight=0.5)
    full = classify_tensors(_hp(), tensors, bytes_per_weight=2.0)
    assert full.estimated_weight_bytes == 4 * half.estimated_weight_bytes


def test_report_to_dict_shape():
    payload = classify_file(FIXTURES / "model_q8_0.gguf").to_dict()
    assert payload["status"] == STATUS_SUPPORTED
    assert payload["supported"] is True
    assert payload["hyperparams"]["embedding_length"] == 64
    assert payload["breakdown"]
