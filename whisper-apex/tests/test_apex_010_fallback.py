"""APEX-010 acceptance: local->local fallback preserves context; cloud blocked for private data."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ChatMessage, GenerationResponse, ProviderCapabilities  # noqa: E402
from apex.providers.fallback import (  # noqa: E402
    FallbackPolicy,
    ProviderEndpoint,
    ProviderFallbackExecutor,
    classify_messages,
    FallbackExhaustedError,
)


class FakeProvider:
    def __init__(self, name, *, fail=False, mutate=False, reply=None):
        self.name = name
        self.fail = fail
        self.mutate = mutate
        self.reply = reply or f"reply-from-{name}"
        self.calls = []

    def list_models(self):
        return [{"id": "fake-model"}]

    def capabilities(self, model):
        return ProviderCapabilities()

    def generate(self, model, messages, *, tools=None, temperature=0.2, max_tokens=1024):
        snapshot = [(m.role, m.content) for m in messages]
        self.calls.append((model, snapshot, copy.deepcopy(tools), temperature, max_tokens))
        if self.mutate:
            messages.append(ChatMessage("user", "INJECTED"))
            messages[0].content = "CORRUPTED"
        if self.fail:
            raise RuntimeError(f"{self.name} unavailable")
        return GenerationResponse(content=self.reply, model=model, provider=self.name)

    def stream(self, model, messages, **kw):
        yield self.reply


def _msgs(text="hello there"):
    return [ChatMessage("system", "be helpful"), ChatMessage("user", text)]


def _ep(name, provider, local=True, priority=100):
    return ProviderEndpoint(name=name, provider=provider, model="fake-model",
                            is_local=local, priority=priority)


def test_local_to_local_fallback_preserves_context():
    bad = FakeProvider("local-a", fail=True)
    good = FakeProvider("local-b", mutate=True)  # mutates its copy; must not leak back
    ex = ProviderFallbackExecutor([_ep("local-a", bad, True, 1), _ep("local-b", good, True, 2)])
    msgs = _msgs()
    result = ex.generate(msgs, tools=[{"name": "t"}], temperature=0.0, max_tokens=16)
    assert result.provider == "local-b" and result.response.content == "reply-from-local-b"
    assert [a.outcome for a in result.attempts] == ["error", "success"]
    # Both attempts saw the pristine original context.
    want = [("system", "be helpful"), ("user", "hello there")]
    assert bad.calls[0][1] == want and good.calls[0][1] == want
    assert msgs[0].content == "be helpful" and len(msgs) == 2  # mutation isolated


def test_private_data_never_reaches_unapproved_cloud():
    local = FakeProvider("local", fail=True)
    cloud = FakeProvider("cloud-x")
    ex = ProviderFallbackExecutor(
        [_ep("local", local, True, 1), _ep("cloud-x", cloud, False, 2)])
    msgs = _msgs("my api_key: sk-1234567890abcdef please use it")
    with pytest.raises(FallbackExhaustedError) as ei:
        ex.generate(msgs)
    assert cloud.calls == []  # blocked before any call
    reasons = {a.provider: a.reason for a in ei.value.attempts}
    assert "privacy" in reasons["cloud-x"] and "blocked" in ei.value.message


def test_public_data_may_escalate_to_cloud():
    local = FakeProvider("local", fail=True)
    cloud = FakeProvider("cloud-x")
    ex = ProviderFallbackExecutor([_ep("local", local, True, 1), _ep("cloud-x", cloud, False, 2)])
    result = ex.generate(_msgs("what is the weather today?"))
    assert result.provider == "cloud-x"
    assert cloud.calls and cloud.calls[0][1] == [("system", "be helpful"),
                                                  ("user", "what is the weather today?")]


def test_allowlisted_cloud_may_receive_private_data():
    local = FakeProvider("local", fail=True)
    cloud = FakeProvider("cloud-x")
    ex = ProviderFallbackExecutor(
        [_ep("local", local, True, 1), _ep("cloud-x", cloud, False, 2)],
        FallbackPolicy(cloud_allowlist=frozenset({"cloud-x"})))
    result = ex.generate(_msgs("password: hunter2 but approved vendor"))
    assert result.provider == "cloud-x"


def test_cloud_disabled_policy_blocks_all_external():
    cloud = FakeProvider("cloud-x")
    ex = ProviderFallbackExecutor([_ep("cloud-x", cloud, False, 1)],
                                  FallbackPolicy(allow_cloud=False))
    with pytest.raises(FallbackExhaustedError):
        ex.generate(_msgs("public question"))
    assert cloud.calls == []


def test_classification():
    assert classify_messages(_msgs("hello")) == "public"
    assert classify_messages(_msgs("token sk-abcdefgh12345678")) == "private"
    assert classify_messages(_msgs("mail me at a@b.com")) == "private"
    assert classify_messages(_msgs("BEGIN RSA PRIVATE KEY")) == "private"
    assert classify_messages([ChatMessage("user", "card 4111-1111-1111-1111")]) == "private"


def test_explicit_data_class_override():
    cloud = FakeProvider("cloud-x")
    ex = ProviderFallbackExecutor([_ep("cloud-x", cloud, False, 1)])
    with pytest.raises(FallbackExhaustedError):
        ex.generate(_msgs("innocent text"), data_class="private")
    assert cloud.calls == []


def test_no_providers_exhausted():
    with pytest.raises(FallbackExhaustedError):
        ProviderFallbackExecutor([]).generate(_msgs())


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: local->local fallback preserves context; private data never reaches unapproved cloud")
        print("APEX-010 PASS: provider fallback policy (privacy-gated)")
    raise SystemExit(rc)
