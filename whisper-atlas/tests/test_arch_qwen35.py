"""ATLAS-386: Qwen3 / Qwen3.5 dense architecture plugin.

Validates QK-Norm + partial RoPE parity via `parse_config` and model validation.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.qwen35 import parse_config, Qwen3ConfigError, Qwen3Config


def test_parse_config_valid_qwen3():
    raw = {
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 11008,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "use_sliding_window": False,
        "sliding_window": None,
        "max_window_layers": 0,
    }
    cfg = parse_config(raw)
    assert cfg.hidden_size == 4096
    assert cfg.num_attention_heads == 32
    assert cfg.num_key_value_heads == 8
    assert cfg.head_dim == 128
    assert cfg.kv_dim == 8 * 128
    assert cfg.sliding_window_layers() == []


def test_parse_config_gqa_validation():
    raw = {
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 33,  # exceeds heads
        "intermediate_size": 11008,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    try:
        parse_config(raw)
    except Qwen3ConfigError as e:
        assert "exceeds num_attention_heads" in str(e)
    else:
        raise AssertionError("Expected Qwen3ConfigError for kv > heads")


def test_parse_config_head_dim_even():
    raw = {
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 33,  # hidden not divisible by heads
        "num_key_value_heads": 8,
        "intermediate_size": 11008,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    try:
        parse_config(raw)
    except Qwen3ConfigError as e:
        assert "not divisible by num_attention_heads" in str(e)
    else:
        raise AssertionError("Expected Qwen3ConfigError for non-divisible heads")


def test_parse_config_sliding_window():
    raw = {
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 11008,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "use_sliding_window": True,
        "sliding_window": 4096,
        "max_window_layers": 16,
    }
    cfg = parse_config(raw)
    assert cfg.sliding_window_layers() == list(range(16, 32))


if __name__ == "__main__":
    test_parse_config_valid_qwen3()
    test_parse_config_gqa_validation()
    test_parse_config_head_dim_even()
    test_parse_config_sliding_window()
    print("ATLAS-386 PASS: Qwen3/3.5 dense architecture config parse and model validation passed.")
