"""APEX-022: provider/model router - never assigns tool tasks to models lacking tool support.

Pass token: ``APEX-022 PASS`` (printed when run directly).
"""
import itertools
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ApexError, ChatMessage, ProviderCapabilities  # noqa: E402
from apex.providers.capabilities import ProviderCapabilityRegistry  # noqa: E402
from apex.providers.router import (  # noqa: E402
    DEGRADED, DOWN, HEALTHY, HealthTracker, NoEligibleProviderError, ProviderRouter, RouteCandidate,
    RouteRequest, candidates_from_registry,
)


def caps(tools=True, ctx=8192, local=True, stream=True, struct=False, vision=False):
    return ProviderCapabilities(context_length=ctx, supports_streaming=stream, supports_tools=tools,
                                supports_structured_output=struct, supports_vision=vision, is_local=local)


def cand(provider, model="m", priority=100, **kw):
    return RouteCandidate(provider, model, caps(**kw), priority)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


# ------------------------------------------------------------------ the acceptance property
def test_tool_tasks_never_go_to_models_lacking_tool_support_exhaustive():
    """Every combination of (tools, local) over 4 models x every privacy setting, plus 400 random pools."""
    for tools_flags in itertools.product([True, False], repeat=4):
        pool = [cand(f"p{i}", tools=t, local=(i % 2 == 0), priority=10 * i) for i, t in enumerate(tools_flags)]
        for policy, data in itertools.product(["local_only", "local_preferred", "cloud_allowed"], ["public", "private"]):
            req = RouteRequest(needs_tools=True, privacy_policy=policy, data_class=data,
                               cloud_allowlist=frozenset({"p1"}))
            try:
                d = ProviderRouter(pool).route(req)
            except NoEligibleProviderError:
                continue
            assert d.chosen.capabilities.supports_tools
            assert all(c.capabilities.supports_tools for c in d.ranked)


def test_random_pools_never_violate_tool_or_privacy_rules():
    rng = random.Random(20261212)
    for trial in range(400):
        pool = [cand(f"p{i}", f"m{j}", priority=rng.randrange(0, 200), tools=rng.random() < .5,
                     local=rng.random() < .5, ctx=rng.choice([512, 4096, 32768]), stream=rng.random() < .8,
                     struct=rng.random() < .4, vision=rng.random() < .3)
                for i in range(rng.randrange(1, 5)) for j in range(rng.randrange(1, 3))]
        req = RouteRequest(needs_tools=rng.random() < .6, needs_streaming=rng.random() < .3,
                           needs_structured_output=rng.random() < .3, needs_vision=rng.random() < .2,
                           min_context=rng.choice([0, 1000, 8000]),
                           data_class=rng.choice(["public", "private"]),
                           privacy_policy=rng.choice(["local_only", "local_preferred", "cloud_allowed"]),
                           cloud_allowlist=frozenset(rng.sample([f"p{i}" for i in range(4)], rng.randrange(0, 3))))
        try:
            d = ProviderRouter(pool).route(req)
        except NoEligibleProviderError as e:
            # when it refuses, every candidate must have a recorded reason
            assert len(e.rejected) == len(pool) and all(r.reasons for r in e.rejected)
            continue
        for c in d.ranked:
            k = c.capabilities
            assert (not req.needs_tools or k.supports_tools), trial
            assert (not req.needs_streaming or k.supports_streaming), trial
            assert (not req.needs_structured_output or k.supports_structured_output), trial
            assert (not req.needs_vision or k.supports_vision), trial
            assert k.context_length >= req.min_context, trial
            if req.privacy_policy == "local_only":
                assert k.is_local, trial
            if req.data_class == "private" and not k.is_local:
                assert c.provider in req.cloud_allowlist, trial
        assert d.chosen is d.ranked[0]
        assert len(d.ranked) + len(d.rejected) == len(pool)


def test_unknown_capabilities_are_never_trusted_for_tool_tasks():
    pool = [RouteCandidate("mystery", "x", None), cand("known", tools=False)]
    with pytest.raises(NoEligibleProviderError) as ei:
        ProviderRouter(pool).route(RouteRequest(needs_tools=True))
    text = str(ei.value)
    assert "cannot prove tool support" in text and "does not support tools" in text
    # without a tool requirement an unknown model is still not guessed at
    with pytest.raises(NoEligibleProviderError):
        ProviderRouter([RouteCandidate("mystery", "x", None)]).route(RouteRequest())


def test_tool_capable_model_is_picked_even_when_a_non_tool_model_is_preferred_and_local():
    pool = [cand("local-notools", tools=False, local=True, priority=1), cand("cloud-tools", tools=True, local=False, priority=90)]
    d = ProviderRouter(pool).route(RouteRequest(needs_tools=True, preferred_providers=("local-notools",)))
    assert d.chosen.provider == "cloud-tools"
    assert [(r.provider, r.reasons) for r in d.rejected] == [("local-notools", ("model does not support tools",))]
    # no tool requirement: the preferred local model wins
    assert ProviderRouter(pool).route(RouteRequest(preferred_providers=("local-notools",))).chosen.provider == "local-notools"


# ------------------------------------------------------------------ capability filters
def test_capability_requirements_filter_correctly():
    pool = [cand("small", ctx=2048, struct=True, vision=True), cand("big", ctx=65536, stream=False, struct=False)]
    r = ProviderRouter(pool)
    assert r.route(RouteRequest(min_context=10000)).chosen.provider == "big"
    assert r.route(RouteRequest(needs_streaming=True)).chosen.provider == "small"
    assert r.route(RouteRequest(needs_structured_output=True)).chosen.provider == "small"
    assert r.route(RouteRequest(needs_vision=True)).chosen.provider == "small"
    with pytest.raises(NoEligibleProviderError) as ei:
        r.route(RouteRequest(min_context=10000, needs_vision=True))
    assert any("context 2048 < required 10000" in x for rj in ei.value.rejected for x in rj.reasons)
    assert any("vision" in x for rj in ei.value.rejected for x in rj.reasons)


# ------------------------------------------------------------------ privacy
def test_local_only_never_selects_cloud_even_if_it_is_the_only_capable_model():
    pool = [cand("local-weak", tools=False, local=True), cand("cloud-strong", tools=True, local=False, priority=1)]
    with pytest.raises(NoEligibleProviderError) as ei:
        ProviderRouter(pool).route(RouteRequest(needs_tools=True, privacy_policy="local_only"))
    reasons = {r.provider: r.reasons for r in ei.value.rejected}
    assert "privacy policy local_only forbids cloud providers" in reasons["cloud-strong"]


def test_private_data_stays_local_unless_the_cloud_provider_is_allowlisted():
    pool = [cand("cloud-a", local=False, priority=1), cand("cloud-b", local=False, priority=2)]
    r = ProviderRouter(pool)
    with pytest.raises(NoEligibleProviderError):
        r.route(RouteRequest(data_class="private"))
    d = r.route(RouteRequest(data_class="private", cloud_allowlist=frozenset({"cloud-b"})))
    assert d.chosen.provider == "cloud-b" and [x.provider for x in d.rejected] == ["cloud-a"]
    assert r.route(RouteRequest(data_class="public")).chosen.provider == "cloud-a"


def test_local_preferred_ranks_local_first_but_cloud_allowed_does_not():
    pool = [cand("cloud", local=False, priority=1), cand("local", local=True, priority=90)]
    r = ProviderRouter(pool)
    assert r.route(RouteRequest(privacy_policy="local_preferred")).chosen.provider == "local"
    assert r.route(RouteRequest(privacy_policy="cloud_allowed")).chosen.provider == "cloud"
    assert [c.provider for c in r.route(RouteRequest()).ranked] == ["local", "cloud"]


def test_conversation_with_a_secret_is_classified_private_and_kept_local():
    pool = [cand("cloud", local=False, priority=1), cand("local", local=True, priority=50)]
    r = ProviderRouter(pool)
    secret = [ChatMessage("user", "deploy with api_key = sk-abcdefgh12345678")]
    req = RouteRequest.from_messages(secret, privacy_policy="cloud_allowed")
    assert req.data_class == "private" and r.route(req).chosen.provider == "local"
    plain = RouteRequest.from_messages([ChatMessage("user", "what is 2+2")], privacy_policy="cloud_allowed")
    assert plain.data_class == "public" and r.route(plain).chosen.provider == "cloud"
    assert RouteRequest.from_messages(secret, data_class="public").data_class == "public"  # explicit override wins


# ------------------------------------------------------------------ preferences + determinism
def test_preferred_providers_and_models_are_honoured_in_order():
    pool = [cand("a", "m1", 10), cand("b", "m1", 20), cand("c", "m2", 30)]
    r = ProviderRouter(pool)
    assert r.route(RouteRequest(preferred_providers=("c",))).chosen.provider == "c"
    assert [x.provider for x in r.route(RouteRequest(preferred_providers=("c", "b"))).ranked][:2] == ["c", "b"]
    assert r.route(RouteRequest(preferred_models=("m2",))).chosen.key == ("c", "m2")
    # a preference for an ineligible provider is ignored, not obeyed
    p2 = [cand("a", tools=False), cand("b", tools=True, priority=99)]
    assert ProviderRouter(p2).route(RouteRequest(needs_tools=True, preferred_providers=("a",))).chosen.provider == "b"


def test_priority_breaks_ties_and_ties_are_deterministic_regardless_of_input_order():
    base = [cand("zeta", priority=5), cand("alpha", priority=5), cand("mid", priority=5)]
    orders = {tuple(c.provider for c in ProviderRouter(list(p)).route().ranked) for p in itertools.permutations(base)}
    assert orders == {("alpha", "mid", "zeta")}
    assert ProviderRouter([cand("low", priority=50), cand("high", priority=1)]).route().chosen.provider == "high"


def test_exclude_supports_retry_after_failure():
    pool = [cand("a", priority=1), cand("b", priority=2), cand("b", "m2", priority=3)]
    r = ProviderRouter(pool)
    assert r.route().chosen.provider == "a"
    assert r.route(RouteRequest(exclude=frozenset({"a"}))).chosen.key == ("b", "m")
    assert r.route(RouteRequest(exclude=frozenset({"a", ("b", "m")}))).chosen.key == ("b", "m2")
    with pytest.raises(NoEligibleProviderError):
        r.route(RouteRequest(exclude=frozenset({"a", "b"})))


# ------------------------------------------------------------------ health
def test_health_circuit_opens_probes_and_recovers_with_an_injected_clock():
    clk = Clock()
    h = HealthTracker(failure_threshold=3, cooldown_s=30, clock=clk)
    pool = [cand("flaky", priority=1), cand("steady", priority=50)]
    r = ProviderRouter(pool, h)
    assert h.state("flaky") == HEALTHY and r.route().chosen.provider == "flaky"
    h.record_failure("flaky")
    assert h.state("flaky") == DEGRADED
    assert r.route().chosen.provider == "steady", "a degraded provider ranks below a healthy one"
    h.record_failure("flaky")
    h.record_failure("flaky")
    assert h.state("flaky") == DOWN
    d = r.route()
    assert d.chosen.provider == "steady" and any("DOWN" in x for rj in d.rejected for x in rj.reasons)
    clk.t = 29.9
    assert h.state("flaky") == DOWN
    clk.t = 30.0
    assert h.state("flaky") == DEGRADED, "after the cooldown one probe is allowed"
    h.record_failure("flaky")  # the probe failed: circuit re-opens and the cooldown restarts
    assert h.state("flaky") == DOWN
    clk.t = 59.9
    assert h.state("flaky") == DOWN
    clk.t = 60.0
    h.record_success("flaky", 10)
    assert h.state("flaky") == HEALTHY and r.route().chosen.provider == "flaky"


def test_only_degraded_provider_is_still_used_and_all_down_is_a_clear_error():
    clk = Clock()
    h = HealthTracker(1, 10, clock=clk)
    r = ProviderRouter([cand("only")], h)
    h.record_failure("only")
    with pytest.raises(NoEligibleProviderError, match="DOWN"):
        r.route()
    clk.t = 10
    assert r.route().chosen.provider == "only"  # degraded probe


def test_latency_lowers_rank_but_never_excludes():
    h = HealthTracker()
    r = ProviderRouter([cand("slow", priority=1), cand("fast", priority=40)], h)
    h.record_success("slow", 5000)
    h.record_success("fast", 20)
    assert r.route().chosen.provider == "fast"
    assert {c.provider for c in r.route().ranked} == {"slow", "fast"}


# ------------------------------------------------------------------ integration + validation
def test_candidates_from_the_capability_registry():
    reg = ProviderCapabilityRegistry()
    reg.register("ollama", "qwen", caps(tools=True, local=True))
    reg.register("openai", "gpt", caps(tools=True, local=False))
    reg.register("llama", "tiny", caps(tools=False, local=True))
    r = ProviderRouter(candidates_from_registry(reg, {"openai": 1}))
    assert r.route(RouteRequest(needs_tools=True)).chosen.provider == "ollama"
    assert r.route(RouteRequest(needs_tools=True, privacy_policy="cloud_allowed")).chosen.provider == "openai"
    assert {c.provider for c in r.route(RouteRequest(needs_tools=True)).ranked} == {"ollama", "openai"}


def test_validation_and_explainability():
    with pytest.raises(ApexError) as e1:
        RouteRequest(privacy_policy="whatever")
    assert e1.value.code == "INVALID_ROUTE_REQUEST"
    for bad in ({"data_class": "secret"}, {"min_context": -1}, {"min_context": True}):
        with pytest.raises(ApexError):
            RouteRequest(**bad)
    with pytest.raises(ApexError, match="registered twice"):
        ProviderRouter([cand("a"), cand("a")])
    with pytest.raises(ApexError):
        HealthTracker(failure_threshold=0)
    with pytest.raises(NoEligibleProviderError) as e2:
        ProviderRouter([]).route()
    assert e2.value.code == "NO_ELIGIBLE_PROVIDER" and e2.value.recoverable and "no candidates" in str(e2.value)
    d = ProviderRouter([cand("a", tools=False), cand("b", priority=9)]).route(RouteRequest(needs_tools=True))
    text = d.explain()
    assert "chosen: b/m" in text and "rejected a/m: model does not support tools" in text and "rank 0: b/m" in text


def test_router_does_not_mutate_its_inputs():
    pool = [cand("a"), cand("b", local=False)]
    r = ProviderRouter(pool)
    before = [(c.provider, c.model, c.priority, c.capabilities.supports_tools) for c in r.candidates]
    for _ in range(3):
        r.route(RouteRequest(needs_tools=True, data_class="private"))
    assert before == [(c.provider, c.model, c.priority, c.capabilities.supports_tools) for c in r.candidates]
    r.candidates.clear()  # the public view is a copy
    assert len(r.candidates) == 2


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("PASS: router never routes tool tasks to non-tool models; privacy, health and preference rules enforced")
        print("APEX-022 PASS: provider/model router")
    raise SystemExit(rc)
