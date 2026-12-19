"""Typed TOML fixtures, real disk loading, routing and explicit local-policy validation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
from whisper_lang.ai.config import AIConfig, AIConfigError, AIDisabledError, from_mapping, load_config, parse_config


def test_existing_package_manifest_defaults_and_ai_round_trip():
    config = parse_config('[package]\nname="demo"\nversion="1.0.0"\n')
    provider, model = config.resolve()
    assert provider.name == "atlas" and provider.base_url.startswith("http://127.0.0.1")
    assert model == provider.default_model
    configured = parse_config('''
[package]
name = "demo"
[ai]
provider = "ollama"
model = "tiny:model"
base_url = "http://[::1]:11434/api/generate"
max_tokens = 128
temperature = 0.5
timeout = 7
privacy = "local"
''')
    assert parse_config(configured.to_toml()) == configured
    provider, model = configured.resolve()
    assert provider.name == "ollama" and provider.base_url == configured.base_url and model == "tiny:model"
    assert configured.request_options() == {"model": "tiny:model", "max_tokens": 128, "temperature": 0.5, "timeout": 7.0}


def test_real_read_only_disk_load_and_validated_overrides(tmp_path):
    path = tmp_path / "whisper.toml"
    text = '[package]\nname="demo"\n[ai]\nmax_tokens=64\n'
    path.write_text(text, encoding="utf-8")
    assert load_config(tmp_path, overrides={"max_tokens": 32}).max_tokens == 32
    assert path.read_text(encoding="utf-8") == text
    assert load_config(path).max_tokens == 64
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.toml")
    with pytest.raises(AIConfigError):
        load_config(path, overrides={"max_tokens": True})


def test_disabled_config_is_explicit_and_remote_opt_in_is_required():
    config = parse_config("[ai]\nenabled=false\n")
    with pytest.raises(AIDisabledError):
        config.resolve()
    with pytest.raises(AIDisabledError):
        config.request_options()
    with pytest.raises(AIConfigError, match="local"):
        AIConfig(provider="openai")
    remote = AIConfig(provider="openai", privacy="any")
    assert remote.resolve()[0].name == "openai"


def test_local_privacy_checks_actual_url_not_only_provider_label():
    for url in ("https://example.invalid/v1", "http://127.0.0.1.example.invalid/v1", "http://192.0.2.1/v1"):
        with pytest.raises(AIConfigError, match="local"):
            AIConfig(provider="atlas", base_url=url)
    assert AIConfig(base_url="http://localhost:8787/v1").resolve()[0].name == "atlas"
    for url in ("file:///config", "http://user:password@127.0.0.1/v1", "http://127.0.0.1:0/v1",
                "http://127.0.0.1:bad/v1", "http://127.0.0.1/v1?token=value"):
        with pytest.raises(AIConfigError):
            AIConfig(base_url=url)


def test_unknown_keys_duplicate_toml_and_invalid_types_are_not_silent():
    for source in ('[ai]\nmax_token=2\n', '[ai]\nmax_tokens=2\nmax_tokens=3\n', 'ai="bad"\n',
                   '[ai]\nenabled="false"\n', '[ai]\ntemperature=nan\n', '[ai]\ntimeout=0\n'):
        with pytest.raises(AIConfigError):
            parse_config(source)
    for options in ({"max_tokens": -1}, {"temperature": 3}, {"temperature": True}, {"timeout": float("inf")},
                    {"provider": "missing"}, {"privacy": "unknown"}, {"model": ""}):
        with pytest.raises(AIConfigError):
            AIConfig(**options)
    with pytest.raises(AIConfigError):
        from_mapping({"ai": {"max_tokens": 3}}, overrides={"typo": 2})
