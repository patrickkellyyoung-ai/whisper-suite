"""Tests for atlas.sources.meta_norm (ATLAS-077). Pass token: ATLAS-077 PASS"""
import json
import os
import struct
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from atlas.errors import InvalidModelError  # noqa: E402
from atlas.sources.meta_norm import (  # noqa: E402
    ModelMetadata, compare_metadata, load_metadata, main, metadata_from_hf_config,
)

FIXTURES = os.path.join(ROOT, "fixtures")
LLAMA = os.path.join(FIXTURES, "golden_llama_tiny")
QWEN = os.path.join(FIXTURES, "golden_qwen2_tiny")


def hf(tag):
    path = os.path.join(FIXTURES, tag, "single_safetensors", "config.json")
    with open(path, "r", encoding="utf-8") as handle:
        return metadata_from_hf_config(json.load(handle), path=path)


def golden(tag):
    return load_metadata(os.path.join(FIXTURES, tag, "model_f32.gguf"))


def test_golden_llama_gguf_and_safetensors_metadata_are_identical():
    gguf, safetensors = golden("golden_llama_tiny"), hf("golden_llama_tiny")
    assert gguf == safetensors
    result = compare_metadata(gguf, safetensors)
    assert result.identical and not result.conflicts and result.architecture_match
    assert result.to_dict()["identical"] is True


def test_golden_qwen2_pair_is_identical_on_every_canonical_field():
    gguf, safetensors = golden("golden_qwen2_tiny"), hf("golden_qwen2_tiny")
    result = compare_metadata(gguf, safetensors, strict=True)
    assert result.identical, result.explain()
    assert result.unstated == {"left": [], "right": []}
    assert set(result.shared) >= {
        "vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "intermediate_size", "max_position_embeddings",
        "rms_norm_eps", "rope_theta", "bos_token_id", "eos_token_id",
    }


def test_float32_rounding_makes_eps_compare_equal():
    # GGUF returns float64 widened from float32: 9.999999974752427e-07 for 1e-6.
    raw = struct.unpack("<f", struct.pack("<f", 1e-6))[0]
    assert raw != 1e-6
    gguf = golden("golden_qwen2_tiny")
    assert gguf.config["rms_norm_eps"] == raw
    assert gguf == hf("golden_qwen2_tiny")


def test_field_only_the_gguf_states_is_reported_not_invented():
    # The golden llama GGUF carries no norm epsilon or token ids.
    gguf, safetensors = golden("golden_llama_tiny"), hf("golden_llama_tiny")
    assert "rms_norm_eps" not in gguf.config
    result = compare_metadata(gguf, safetensors, strict=True)
    assert result.identical is False
    assert set(result.unstated["right"]) == {"rms_norm_eps", "bos_token_id", "eos_token_id"}
    assert result.conflicts == {}
    assert "unstated" in result.explain()


def test_architecture_mismatch_is_not_identical():
    gguf = golden("golden_llama_tiny")
    changed = ModelMetadata(architecture="qwen2", config=dict(gguf.config),
                            source_format="mem", unstated=())
    result = compare_metadata(gguf, changed)
    assert result.architecture_match is False and result.identical is False
    assert result.explain() == "different architectures"


def test_conflicting_shared_value_is_reported_with_both_values():
    safetensors = hf("golden_qwen2_tiny")
    tampered = ModelMetadata(
        architecture=safetensors.architecture,
        config={**safetensors.config, "hidden_size": 128},
        source_format="mem",
    )
    result = compare_metadata(safetensors, tampered)
    assert result.identical is False
    assert result.conflicts["hidden_size"] == (64, 128)
    assert "hidden_size" in result.explain()


def test_load_metadata_sniffs_format_from_content_not_filename(tmp_path):
    with open(os.path.join(FIXTURES, "golden_llama_tiny", "single_safetensors",
                           "config.json"), "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    no_extension = tmp_path / "looks_like_a_model"
    no_extension.write_text(json.dumps(raw), encoding="utf-8")
    meta = load_metadata(str(no_extension))
    assert meta.source_format == "hf-config" and meta.architecture == "llama"
    assert meta.extras["model_type"] == "llama"


def test_gguf_metadata_carries_extras_and_tensor_count():
    gguf = golden("golden_llama_tiny")
    assert gguf.source_format == "gguf"
    assert gguf.extras["general.name"] == "golden-llama-tiny"
    assert gguf.extras["tensor_count"] > 0
    assert gguf.source_path.endswith("model_f32.gguf")


def test_to_dict_is_stable_json_on_canonical_keys():
    meta = golden("golden_qwen2_tiny")
    payload = json.loads(meta.as_json())
    assert "architecture" not in payload["config"]
    assert payload["architecture"] == "qwen2"
    expected_order = [k for k in ("vocab_size", "hidden_size", "num_hidden_layers",
                                  "num_attention_heads", "num_key_value_heads",
                                  "intermediate_size", "max_position_embeddings",
                                  "rms_norm_eps", "rope_theta", "bos_token_id",
                                  "eos_token_id") if k in payload["config"]]
    assert list(payload["config"]) == expected_order


def test_missing_file_is_a_typed_error(tmp_path):
    with pytest.raises(InvalidModelError) as exc:
        load_metadata(str(tmp_path / "nope.gguf"))


    assert isinstance(exc.value, InvalidModelError)
def test_cli_self_check_prints_pass_token(capsys):
    assert main([]) == 0
    assert "ATLAS-077 PASS" in capsys.readouterr().out


def test_cli_with_paths_dumps_metadata(capsys):
    path = os.path.join(FIXTURES, "golden_qwen2_tiny", "model_f32.gguf")
    assert main([path]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["architecture"] == "qwen2" and payload["source_format"] == "gguf"
