"""Tests for atlas.arch.config_schema (ATLAS-092). Pass token: ATLAS-092 PASS"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from atlas.arch.config_schema import (  # noqa: E402
    ConfigSchemaError, FIELD_SPECS, canonical_config, main, validate_config,
)

GOOD = {
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 32000,
    "hidden_size": 512,
    "num_hidden_layers": 8,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "intermediate_size": 1376,
    "max_position_embeddings": 8192,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
}


def expect_error(config, field):
    try:
        validate_config(config)
    except ConfigSchemaError as exc:
        assert exc.field == field, (exc.field, field)
        assert exc.code == "INVALID_HYPERPARAM"
        assert exc.constraint
        assert exc.to_dict()["field"] == field
        assert "value" in exc.to_dict() and "source_key" in exc.to_dict()
        return exc
    raise AssertionError(f"expected ConfigSchemaError for {field}")


def test_good_config_is_accepted_and_normalised():
    out = validate_config(GOOD)
    assert out["vocab_size"] == 32000
    assert out["norm_eps"] == 1e-5  # rms_norm_eps canonicalised
    assert out["rope_theta"] == 10000.0
    assert "tie_word_embeddings" not in out  # absent optional field stays absent
    assert canonical_config(GOOD) == out
    # unknown HF keys are ignored, not rejected
    assert "architectures" not in json.dumps(out)


def test_zero_and_negative_vocab_size_rejected():
    for bad in (0, -1, -32000):
        expect_error({**GOOD, "vocab_size": bad}, "vocab_size")


def test_zero_and_negative_rope_theta_rejected():
    for bad in (0, 0.0, -1.0):
        expect_error({**GOOD, "rope_theta": bad}, "rope_theta")


def test_zero_and_negative_eps_rejected():
    for bad in (0, 0.0, -1e-5):
        expect_error({**GOOD, "rms_norm_eps": bad}, "norm_eps")


def test_layer_norm_eps_alias_is_validated():
    cfg = {k: v for k, v in GOOD.items() if k != "rms_norm_eps"}
    cfg["layer_norm_eps"] = 0
    exc = expect_error(cfg, "norm_eps")
    assert exc.source_key == "layer_norm_eps"
    assert "layer_norm_eps" in str(exc)


def test_every_numeric_field_rejects_zero_when_it_has_a_range():
    for spec in FIELD_SPECS:
        if spec.min_exclusive is None or spec.kind == "boolean":
            continue
        cfg = dict(GOOD)
        cfg.pop("rms_norm_eps", None)
        cfg[spec.name] = 0
        expect_error(cfg, spec.name)


def test_boolean_is_not_a_number():
    expect_error({**GOOD, "num_hidden_layers": True}, "num_hidden_layers")


def test_non_numeric_string_rejected():
    expect_error({**GOOD, "hidden_size": "512"}, "hidden_size")


def test_float_integer_accepted_but_true_fraction_rejected():
    assert validate_config({**GOOD, "vocab_size": 32000.0})["vocab_size"] == 32000
    expect_error({**GOOD, "vocab_size": 32000.5}, "vocab_size")


def test_nan_and_infinity_rejected():
    for bad in (float("nan"), float("inf")):
        expect_error({**GOOD, "rope_theta": bad}, "rope_theta")


def test_missing_required_vocab_size():
    cfg = dict(GOOD)
    del cfg["vocab_size"]
    expect_error(cfg, "vocab_size")


def test_gqa_grouping_must_divide_heads():
    expect_error({**GOOD, "num_key_value_heads": 3}, "num_key_value_heads")


def test_hidden_size_must_divide_heads():
    expect_error({**GOOD, "hidden_size": 500, "head_dim": None}, "hidden_size")


def test_head_dim_must_match_hidden_over_heads():
    expect_error({**GOOD, "head_dim": 32}, "head_dim")
    assert validate_config({**GOOD, "head_dim": 64})["head_dim"] == 64


def test_non_mapping_config_rejected():
    for bad in ([], "config", 7, None):
        try:
            validate_config(bad)
        except ConfigSchemaError as exc:
            assert exc.constraint == "must be a mapping of hyperparameters"
        else:
            raise AssertionError(f"expected rejection for {bad!r}")


def test_error_message_names_field_and_constraint():
    exc = expect_error({**GOOD, "rope_theta": -5}, "rope_theta")
    text = str(exc)
    assert "rope_theta" in text and "> 0" in text


def test_cli_returns_zero_and_pass_token_on_valid_file(tmp_path, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(GOOD), encoding="utf-8")
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "ATLAS-092 PASS" in out
    assert json.loads(out.split("ATLAS-092 PASS")[0])["ok"] is True


def test_cli_with_no_arguments_runs_self_check(capsys):
    assert main([]) == 0
    assert "ATLAS-092 PASS" in capsys.readouterr().out


def test_cli_returns_one_with_typed_error_on_invalid_file(tmp_path, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**GOOD, "vocab_size": 0}), encoding="utf-8")
    assert main([str(path)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["error"]["field"] == "vocab_size"
    assert payload["error"]["code"] == "INVALID_HYPERPARAM"
