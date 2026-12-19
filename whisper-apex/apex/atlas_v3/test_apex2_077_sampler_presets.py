"""Verify durable per-model choices and their actual wire options."""
import pytest

from sampler_presets import ModelSamplerProfiles


def test_profiles_round_trip_without_cross_model_bleed(tmp_path):
    database = tmp_path / "profiles.db"
    profiles = ModelSamplerProfiles(database)
    profiles.assign("vendor/Qwen", "json")
    profiles.assign("vendor/qwen", "fast")
    profiles = ModelSamplerProfiles(database)
    json_options = profiles.resolve("vendor/Qwen").request_options()
    fast_options = profiles.resolve("vendor/qwen").request_options()
    assert json_options["response_format"] == {"type": "json_object"}
    assert fast_options["max_tokens"] < json_options["max_tokens"]
    assert "response_format" not in fast_options
    assert profiles.resolve("another/model") is None


def test_overwrite_clear_and_rejected_assignment(tmp_path):
    profiles = ModelSamplerProfiles(tmp_path / "profiles.db")
    profiles.assign("first", "coding")
    coding = profiles.resolve("first").request_options()
    profiles.assign("first", "roleplay")
    roleplay = profiles.resolve("first").request_options()
    assert roleplay["temperature"] > coding["temperature"]
    with pytest.raises(ValueError, match="Unknown sampler preset"):
        profiles.assign("first", "not-a-mode")
    assert profiles.resolve("first").request_options() == roleplay
    assert profiles.clear("first") is True
    assert profiles.clear("first") is False
    assert profiles.resolve("first") is None
