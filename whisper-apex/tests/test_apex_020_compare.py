"""APEX-020 acceptance: comparison harness computes real metrics from executed requests."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ChatMessage, GenerationResponse, ProviderCapabilities  # noqa: E402
from apex.providers.compare import compare_providers  # noqa: E402
from apex.providers.fallback import ProviderEndpoint  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, ms):
        self.t += ms / 1000.0


class ScriptedProvider:
    """Real callable provider: scripted latency/failure/tool behavior."""

    def __init__(self, name, clock, *, latency_ms=10, fail_every=0,
                 tool_mode=None, prompt_tokens=5, completion_tokens=7):
        self.name = name
        self.clock = clock
        self.latency_ms = latency_ms
        self.fail_every = fail_every
        self.tool_mode = tool_mode  # None | "valid" | "invalid"
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls = 0

    def list_models(self):
        return [{"id": "m"}]

    def capabilities(self, model):
        return ProviderCapabilities()

    def generate(self, model, messages, *, tools=None, temperature=0.2, max_tokens=1024):
        self.calls += 1
        self.clock.advance(self.latency_ms * self.calls if self.fail_every else self.latency_ms)
        if self.fail_every and self.calls % self.fail_every == 0:
            raise RuntimeError(f"{self.name} scripted failure")
        tool_calls = []
        if self.tool_mode == "valid":
            tool_calls = [{"id": "c1", "name": "search", "arguments": {"q": "x"}}]
        elif self.tool_mode == "invalid":
            tool_calls = [{"name": "search"}]  # missing id -> invalid
        return GenerationResponse(content="ok", model=model, provider=self.name,
                                  tool_calls=tool_calls,
                                  prompt_tokens=self.prompt_tokens,
                                  completion_tokens=self.completion_tokens)

    def stream(self, model, messages, **kw):
        yield "ok"


def _ep(name, provider):
    return ProviderEndpoint(name=name, provider=provider, model="m", is_local=True)


SCENARIOS = [[ChatMessage("user", f"q{i}")] for i in range(4)]


def test_metrics_from_executed_requests():
    clock = Clock()
    fast = ScriptedProvider("fast", clock, latency_ms=10, tool_mode="valid")
    flaky = ScriptedProvider("flaky", clock, latency_ms=30, fail_every=2, tool_mode="invalid")
    report = compare_providers([_ep("fast", fast), _ep("flaky", flaky)], SCENARIOS,
                               tools=[{"name": "search"}], time_fn=clock)
    f = report.by_name("fast")
    assert (f.requests, f.successes, f.errors) == (4, 4, 0)
    assert f.error_rate == 0.0 and f.mean_latency_ms == pytest.approx(10.0)
    assert f.p95_latency_ms == pytest.approx(10.0)
    assert f.prompt_tokens == 20 and f.completion_tokens == 28
    assert f.tool_call_responses == 4 and f.tool_call_successes == 4
    assert f.tool_call_success_rate == 1.0
    fl = report.by_name("flaky")
    assert (fl.requests, fl.successes, fl.errors) == (4, 2, 2)
    assert fl.error_rate == 0.5
    assert fl.tool_call_responses == 2 and fl.tool_call_successes == 0
    assert fl.tool_call_success_rate == 0.0
    assert fast.calls == 4 and flaky.calls == 4  # every scenario really executed
    assert report.ranking() == ["fast", "flaky"]


def test_latency_p95_and_ranking_tiebreaks():
    clock = Clock()
    slow = ScriptedProvider("slow", clock, latency_ms=50)
    mid = ScriptedProvider("mid", clock, latency_ms=20)
    report = compare_providers([_ep("slow", slow), _ep("mid", mid)],
                               [[ChatMessage("user", "q")]], time_fn=clock, repeats=3)
    assert report.by_name("slow").mean_latency_ms == pytest.approx(50.0)
    assert report.by_name("mid").p95_latency_ms == pytest.approx(20.0)
    assert report.ranking() == ["mid", "slow"]  # equal success -> lower p95 wins


def test_report_is_json_serializable():
    import json
    clock = Clock()
    p = ScriptedProvider("p", clock)
    report = compare_providers([_ep("p", p)], SCENARIOS, time_fn=clock)
    data = json.loads(json.dumps(report.to_dict()))
    assert data["scenarios"] == 4 and data["providers"][0]["provider"] == "p"
    assert data["ranking"] == ["p"]


def test_empty_providers_and_bad_repeats():
    report = compare_providers([], SCENARIOS)
    assert report.providers == [] and report.ranking() == []
    with pytest.raises(ValueError):
        compare_providers([], SCENARIOS, repeats=0)


def test_context_isolation_between_providers():
    seen = []

    class Recording(ScriptedProvider):
        def generate(self, model, messages, **kw):
            seen.append([(m.role, m.content) for m in messages])
            messages.append(ChatMessage("user", "MUTATED"))
            return super().generate(model, messages, **kw)

    clock = Clock()
    a = Recording("a", clock)
    b = Recording("b", clock)
    compare_providers([_ep("a", a), _ep("b", b)], [SCENARIOS[0]], time_fn=clock)
    assert seen[0] == seen[1] == [("user", "q0")]  # mutation never leaks across providers


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: comparison harness computes latency/tool/token/error metrics from executed requests")
        print("APEX-020 PASS: provider comparison harness")
    raise SystemExit(rc)
