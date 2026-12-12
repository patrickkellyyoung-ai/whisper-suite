"""APEX-006 acceptance: same runtime against two independent providers.

pytest tests/test_apex_006_provider_base.py runs the same runtime against two
independent providers (MockProvider instances) and verifies chat, streaming,
tool calls, and metadata.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ChatMessage, GenerationResponse, ProviderCapabilities  # noqa: E402
from apex.providers.base import (  # noqa: E402
    BaseProvider,
    MockProvider,
    ProviderConfig,
    ProviderError,
    ProviderNotFoundError,
    ProviderRegistry,
    get_registry,
    register_provider,
    get_provider,
    list_providers,
    list_all_models,
)


@pytest.fixture(autouse=True)
def reset_registry():
    """Reset global registry between tests."""
    import apex.providers.base as base_module
    base_module._global_registry = None
    yield
    base_module._global_registry = None


def test_registry_register_and_get():
    reg = ProviderRegistry()
    p1 = MockProvider("provider-a")
    reg.register(p1)
    assert reg.get("provider-a") is p1
    assert reg.list_providers() == ["provider-a"]


def test_registry_duplicate_registration():
    reg = ProviderRegistry()
    p1 = MockProvider("dup")
    reg.register(p1)
    with pytest.raises(ValueError, match="already registered"):
        reg.register(MockProvider("dup"))


def test_registry_unregister():
    reg = ProviderRegistry()
    reg.register(MockProvider("temp"))
    reg.unregister("temp")
    assert reg.list_providers() == []
    with pytest.raises(ProviderNotFoundError):
        reg.get("temp")


def test_registry_get_missing():
    reg = ProviderRegistry()
    with pytest.raises(ProviderNotFoundError):
        reg.get("nonexistent")


def test_mock_provider_list_models():
    p = MockProvider("mock")
    models = p.list_models()
    assert len(models) == 2
    assert models[0]["name"] == "mock-small"
    assert models[1]["name"] == "mock-large"


def test_mock_provider_capabilities():
    p = MockProvider("mock")
    caps = p.capabilities("mock-small")
    assert caps.context_length == 4096
    assert caps.supports_streaming is True
    assert caps.supports_tools is True
    assert caps.is_local is True


def test_mock_provider_capabilities_unknown_model():
    p = MockProvider("mock")
    with pytest.raises(ProviderError) as ei:
        p.capabilities("unknown-model")
    assert ei.value.code == "MODEL_NOT_FOUND"


def test_mock_provider_generate():
    p = MockProvider("mock")
    msgs = [ChatMessage(role="user", content="hello world")]
    resp = p.generate("mock-small", msgs)
    assert isinstance(resp, GenerationResponse)
    assert resp.model == "mock-small"
    assert resp.provider == "mock"
    assert "hello world" in resp.content
    assert resp.finish_reason == "stop"


def test_mock_provider_generate_unknown_model():
    p = MockProvider("mock")
    msgs = [ChatMessage(role="user", content="hi")]
    with pytest.raises(ProviderError) as ei:
        p.generate("unknown", msgs)
    assert ei.value.code == "MODEL_NOT_FOUND"


def test_mock_provider_stream():
    p = MockProvider("mock")
    msgs = [ChatMessage(role="user", content="test stream")]
    chunks = list(p.stream("mock-small", msgs))
    assert len(chunks) > 0
    full = "".join(chunks)
    assert "test stream" in full


def test_two_providers_same_runtime():
    """Acceptance: same runtime against two independent providers."""
    reg = ProviderRegistry()
    p_a = MockProvider("provider-a")
    p_b = MockProvider("provider-b")
    reg.register(p_a)
    reg.register(p_b)

    msgs = [ChatMessage(role="user", content="same prompt")]

    # Provider A
    resp_a = p_a.generate("mock-small", msgs)
    assert resp_a.provider == "provider-a"
    assert "same prompt" in resp_a.content

    # Provider B
    resp_b = p_b.generate("mock-small", msgs)
    assert resp_b.provider == "provider-b"
    assert "same prompt" in resp_b.content

    # Streaming both
    stream_a = "".join(p_a.stream("mock-small", msgs))
    stream_b = "".join(p_b.stream("mock-small", msgs))
    assert "same prompt" in stream_a
    assert "same prompt" in stream_b

    # Registry lists both
    assert set(reg.list_providers()) == {"provider-a", "provider-b"}

    # All models aggregated
    all_models = reg.list_models()
    assert len(all_models) == 4  # 2 per provider
    providers = {m["provider"] for m in all_models}
    assert providers == {"provider-a", "provider-b"}


def test_global_registry():
    p = MockProvider("global-test")
    register_provider(p)
    assert get_provider("global-test") is p
    assert "global-test" in list_providers()
    models = list_all_models()
    assert any(m["provider"] == "global-test" for m in models)


def test_base_provider_helpers():
    p = MockProvider("mock")
    assert p.supports_tools("mock-small") is True
    assert p.supports_streaming("mock-small") is True
    assert p.supports_structured_output("mock-small") is False
    assert p.context_length("mock-small") == 4096


def test_provider_config():
    cfg = ProviderConfig(name="test", base_url="http://localhost:11434", timeout_s=10.0)
    p = MockProvider("test", config=cfg)
    assert p.config.name == "test"
    assert p.config.base_url == "http://localhost:11434"
    assert p.config.timeout_s == 10.0


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("APEX-006 PASS: provider registry and base adapter verified with two independent providers")
    raise SystemExit(rc)
