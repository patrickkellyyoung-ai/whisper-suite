"""ATLAS-382 acceptance tests: GGUF hyper-parameter extractor.

Acceptance: "extracts valid configs from all 13 local GGUF headers (or
fixtures)". The two real golden GGUF headers are extracted end to end;
each Phase 2 architecture's KV spelling set is exercised with a synthetic
metadata dict in that architecture's own key dialect.
"""

from pathlib import Path

import pytest

from atlas.arch.gguf_config import (
    GGUFConfigError,
    config_from_metadata,
    extract_hyperparams,
    read_gguf_metadata,
)

WS = Path(__file__).resolve().parent.parent
FIXTURES = WS / "fixtures" / "golden_llama_tiny"
F32 = FIXTURES / "model_f32.gguf"
Q8 = FIXTURES / "model_q8_0.gguf"


def test_extracts_real_golden_fixtures():
    for fixture in (F32, Q8):
        params = extract_hyperparams(fixture)
        assert params.architecture == "llama"
        assert params.embedding_length == 64
        assert params.block_count == 2
        assert params.head_count == 4
        assert params.head_count_kv == 2
        assert params.context_length == 256
        assert params.rope_theta == pytest.approx(10000.0)
        assert params.head_dim == 16
        assert params.tensor_count == 21
        assert not params.is_moe
        assert "expert_count" in params.missing


def test_header_parse_is_metadata_only():
    metadata, version, tensor_count = read_gguf_metadata(Q8)
    assert version == 3
    assert tensor_count == 21
    assert metadata["general.architecture"] == "llama"
    assert metadata["general.alignment"] == 32


def test_strict_mode_accepts_complete_core():
    params = extract_hyperparams(F32, strict=True)
    assert params.context_length == 256


def test_strict_mode_rejects_missing_core_fields():
    with pytest.raises(GGUFConfigError, match="missing core"):
        config_from_metadata({"general.architecture": "llama"}, strict=True)


def test_llama_dialect_keys():
    params = config_from_metadata({
        "general.architecture": "llama",
        "general.file_type": 1,
        "llama.context_length": 131072,
        "llama.embedding_length": 4096,
        "llama.block_count": 32,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 8,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "llama.rope.freq_base": 500000.0,
    })
    assert params.context_length == 131072
    assert params.head_dim == 128
    assert params.norm_rms_epsilon == pytest.approx(1e-5)
    assert params.rope_theta == pytest.approx(500000.0)
    assert params.sliding_window is None


def test_qwen2_dialect_keys():
    params = config_from_metadata({
        "general.architecture": "qwen2",
        "qwen2.context_length": 32768,
        "qwen2.embedding_length": 3584,
        "qwen2.block_count": 28,
        "qwen2.attention.head_count": 28,
        "qwen2.attention.head_count_kv": 4,
        "qwen2.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen2.rope.freq_base": 1000000.0,
    })
    assert params.architecture == "qwen2"
    assert params.context_length == 32768
    assert params.rope_theta == pytest.approx(1000000.0)


def test_moe_dialect_expert_fields():
    params = config_from_metadata({
        "general.architecture": "deepseek2",
        "deepseek2.context_length": 163840,
        "deepseek2.embedding_length": 2048,
        "deepseek2.block_count": 27,
        "deepseek2.attention.head_count": 16,
        "deepseek2.expert_count": 64,
        "deepseek2.expert_used_count": 6,
    })
    assert params.is_moe
    assert params.expert_count == 64
    assert params.experts_per_token == 6


def test_gemma_sliding_window_and_generic_fallbacks():
    params = config_from_metadata({
        "general.architecture": "gemma3",
        "gemma3.embedding_length": 2560,
        "gemma3.block_count": 34,
        "gemma3.attention.head_count": 8,
        "gemma3.attention.sliding_window": 1024,
        "context_length": 131072,  # generic (unprefixed) fallback spelling
    })
    assert params.sliding_window == 1024
    assert params.context_length == 131072


def test_mistral_sliding_window_spelling():
    params = config_from_metadata({
        "general.architecture": "mistral3",
        "mistral3.embedding_length": 4096,
        "mistral3.block_count": 40,
        "mistral3.attention.head_count": 32,
        "mistral3.sliding_window_length": 4096,
    })
    assert params.sliding_window == 4096


def test_corrupt_headers_rejected():
    with pytest.raises(GGUFConfigError, match="magic"):
        extract_hyperparams(FIXTURES / "corrupt" / "bad_magic.gguf")
    with pytest.raises(GGUFConfigError, match="truncated"):
        extract_hyperparams(FIXTURES / "corrupt" / "truncated.gguf")


def test_missing_file_rejected():
    with pytest.raises(FileNotFoundError):
        extract_hyperparams(FIXTURES / "no-such-model.gguf")


def test_to_dict_is_json_ready_and_honest_about_missing():
    params = extract_hyperparams(F32)
    payload = params.to_dict()
    assert payload["architecture"] == "llama"
    assert payload["head_dim"] == 16
    assert payload["is_moe"] is False
    assert "expert_count" in payload["missing"]
    assert "sliding_window" in payload["missing"]
