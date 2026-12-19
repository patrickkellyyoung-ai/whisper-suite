"""Tests for the deterministic offline mock AI provider (WHISP-361)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.ai_cache import AiCache  # noqa: E402
from whisper_lang.ai.ask_runtime import AskRuntime  # noqa: E402
from whisper_lang.ai.mock_provider import (  # noqa: E402
    PASS_TOKEN,
    MockProvider,
    MockProviderError,
    mock_provider,
    replay,
)
from whisper_lang.ai.provider_router import ProviderRouter  # noqa: E402


@pytest.fixture()
def provider():
    return MockProvider()


# ------------------------------------------------------------------ determinism
def test_same_request_is_byte_identical(provider):
    assert provider.complete("hello") == provider.complete("hello")


def test_separate_instances_agree():
    a = MockProvider()
    b = MockProvider()
    assert a.complete("same prompt", temperature=0) == b.complete("same prompt", temperature=0)


def test_different_prompts_differ(provider):
    assert provider.complete("alpha") != provider.complete("beta")


def test_seed_changes_output():
    a = MockProvider(seed="one")
    b = MockProvider(seed="two")
    assert a.complete("prompt") != b.complete("prompt")


def test_options_change_output(provider):
    assert provider.complete("p", temperature=0) != provider.complete("p", temperature=0.9)


def test_unicode_prompt_is_supported(provider):
    text = provider.complete("解释 这个 ✅")
    assert isinstance(text, str) and text


def test_empty_prompt_rejected(provider):
    with pytest.raises(ValueError):
        provider.complete("   ")


def test_non_str_prompt_rejected(provider):
    with pytest.raises(TypeError):
        provider.complete(123)  # type: ignore[arg-type]


# ------------------------------------------------------------------ shaping
def test_schema_mode_returns_requested_keys_and_types(provider):
    schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "score": {"type": "integer"},
            "ratio": {"type": "number"},
            "flagged": {"type": "boolean"},
            "tags": {"type": "array"},
            "nested": {"type": "object"},
            "nothing": {"type": "null"},
        },
    }
    payload = json.loads(provider.complete("make json", schema=schema))
    assert set(payload) == set(schema["properties"])
    assert isinstance(payload["title"], str)
    assert isinstance(payload["score"], int)
    assert isinstance(payload["ratio"], (int, float))
    assert isinstance(payload["flagged"], bool)
    assert isinstance(payload["tags"], list)
    assert isinstance(payload["nested"], dict)
    assert payload["nothing"] is None


def test_schema_mode_is_deterministic(provider):
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    assert provider.complete("x", schema=schema) == provider.complete("x", schema=schema)


def test_response_format_alias_works(provider):
    fmt = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    assert set(json.loads(provider.complete("p", response_format=fmt))) == {"ok"}


def test_json_flag_with_keys(provider):
    payload = json.loads(provider.complete("p", json=True, keys=["alpha", "beta"]))
    assert sorted(payload) == ["alpha", "beta"]


def test_labels_mode_returns_one_of_the_labels(provider):
    labels = ["positive", "negative", "neutral"]
    for prompt in ["a", "b", "c", "d"]:
        assert provider.complete(prompt, labels=labels) in labels


def test_labels_mode_is_stable(provider):
    labels = ["yes", "no"]
    assert provider.complete("q", labels=labels) == provider.complete("q", labels=labels)


def test_empty_labels_rejected(provider):
    with pytest.raises(ValueError):
        provider.complete("q", labels=[])


def test_text_output_mentions_the_prompt_topic(provider):
    assert "ledger" in provider.complete("summarise the ledger")


# ------------------------------------------------------------------ scripting
def test_exact_script_overrides_generation(provider):
    provider.set_script({"fixed": "pinned answer"})
    assert provider.complete("fixed") == "pinned answer"
    assert provider.complete("other") != "pinned answer"


def test_callable_script_receives_options():
    provider = MockProvider()
    provider.set_script({"q": lambda options: f"temp={options['temperature']}"})
    assert provider.complete("q", temperature=0.2) == "temp=0.2"


def test_predicate_script_matches_by_prefix(provider):
    provider.set_script([(lambda prompt: prompt.startswith("summarise"), "SUMMARY")])
    assert provider.complete("summarise this") == "SUMMARY"
    assert provider.complete("translate this") != "SUMMARY"


def test_constructor_accepts_script_and_mapping_values():
    provider = MockProvider(script={"a": "1", "b": "2"})
    assert provider.complete("a") == "1"
    assert provider.complete("b") == "2"


def test_invalid_script_entries_rejected():
    with pytest.raises(TypeError):
        MockProvider(script=[("not callable", "x")])


def test_replay_helper_pairs_entries():
    player = replay(["p1", "r1", "p2", "r2"])
    assert player.complete("p1") == "r1"
    assert player.complete("p2") == "r2"


def test_replay_requires_even_entries():
    with pytest.raises(ValueError):
        replay(["only-one"])


# ------------------------------------------------------------------ failures
def test_fail_next_raises_once_then_recovers(provider):
    provider.fail_next()
    with pytest.raises(MockProviderError):
        provider.complete("boom")
    assert provider.complete("boom")


def test_fail_next_with_custom_error(provider):
    provider.fail_next(RuntimeError("network down"), times=2)
    with pytest.raises(RuntimeError, match="network down"):
        provider.complete("a")
    with pytest.raises(RuntimeError):
        provider.complete("a")
    provider.complete("a")


def test_latency_validation():
    with pytest.raises(ValueError):
        MockProvider(latency=-1)


# ------------------------------------------------------------------ call log
def test_calls_are_recorded_with_options(provider):
    provider.complete("track me", temperature=0.3)
    assert provider.calls_made == 1
    call = provider.last_call
    assert call.prompt == "track me"
    assert call.options["temperature"] == 0.3
    assert call.model == provider.model
    assert call.matches("track me", temperature=0.3)
    assert not call.matches("track me", temperature=0.9)


def test_prompts_and_responses_helpers(provider):
    provider.complete("one")
    provider.complete("two")
    assert provider.prompts() == ["one", "two"]
    assert len(provider.responses()) == 2


def test_reset_clears_calls_and_failures(provider):
    provider.complete("before")
    provider.fail_next()
    provider.reset()
    assert provider.calls_made == 0
    assert provider.complete("after")  # queued failure is gone


def test_provider_is_callable(provider):
    assert provider("callable prompt") == provider.complete("callable prompt")


# ------------------------------------------------------------------ streaming
def test_stream_concatenates_to_complete(provider):
    prompt = "stream this prompt"
    assert "".join(provider.stream(prompt, chunk_size=4)) == provider.complete(prompt)


def test_stream_chunks_respect_size(provider):
    chunks = list(provider.stream("a longer prompt for chunking", chunk_size=5))
    assert all(len(chunk) <= 5 for chunk in chunks)
    assert len(chunks) > 1


def test_stream_rejects_bad_chunk_size(provider):
    with pytest.raises(ValueError):
        list(provider.stream("p", chunk_size=0))


# ------------------------------------------------------------------ integrations
def test_ask_runtime_handler_integration():
    provider = MockProvider()
    runtime = AskRuntime(handler=provider.handler, model=provider.model)
    first = runtime.ask("what is 2+2?")
    second = runtime.ask("what is 2+2?")
    assert first.ok and first.text == second.text
    assert first.model == provider.model


def test_ask_runtime_sees_provider_errors():
    provider = MockProvider()
    provider.fail_next(RuntimeError("offline"))
    runtime = AskRuntime(handler=provider.handler)
    result = runtime.ask("anything")
    assert result.ok is False
    assert "offline" in (result.error or "")


def test_provider_router_integration():
    provider = MockProvider(model="mock-x")
    router = provider.register(ProviderRouter())
    config, model = router.route("mock:custom")
    assert config.name == "mock"
    assert config.api_style == "mock"
    assert model == "custom"


def test_config_uses_offline_url(provider):
    config = provider.config()
    assert config.base_url.startswith("mock://")
    assert config.default_model == provider.model


def test_cache_integration_reuses_answers(tmp_path):
    cache = AiCache(tmp_path, enabled=True)
    provider = MockProvider(cache=cache)
    first = provider.complete("cache me")
    second = provider.complete("cache me")
    assert first == second
    assert provider.calls_made == 2
    assert cache.stats.hits == 1
    assert cache.stats.writes == 1


def test_mock_provider_factory():
    provider = mock_provider(seed="factory")
    assert isinstance(provider, MockProvider)
    assert provider.seed == "factory"


# ------------------------------------------------------------------ entry point
def test_module_runs_and_reports_pass_token():
    proc = subprocess.run(
        [sys.executable, "-m", "whisper_lang.ai.mock_provider"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    assert PASS_TOKEN in proc.stdout
    assert "deterministic: True" in proc.stdout
    assert "stream matches complete: True" in proc.stdout
