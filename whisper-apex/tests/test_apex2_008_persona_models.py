"""APEX2-008 acceptance: per-persona model routing, fallbacks, budgets, ledger."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.persona_models import (
    MODEL_REGISTRY, PersonaModelError, PersonaModelPolicy, UsageLedger,
    default_policies, models_for_tier,
)
from apex.personas_v2.persona_models import ModelRouter


def _raises(fn):
    try:
        fn()
        raise AssertionError("expected PersonaModelError")
    except PersonaModelError:
        pass


def test_registry_tiers_and_capabilities():
    assert set(MODEL_REGISTRY) == {
        "qwen3.5-4b-local", "qwen3.5-9b-local", "cloud-pro", "cloud-mini"}
    assert [m.model_id for m in models_for_tier("local-fast")] == ["qwen3.5-4b-local"]
    assert {m.model_id for m in models_for_tier("cloud")} == {"cloud-pro", "cloud-mini"}
    _raises(lambda: models_for_tier("quantum"))
    deep = MODEL_REGISTRY["qwen3.5-9b-local"]
    assert deep.meets(frozenset({"structured_output", "tools"}), 60000)
    assert not deep.meets(frozenset(), 70000)  # context too small


def test_routing_preferred_override_fallback():
    router = ModelRouter(default_policies())
    # nova: fast tier preferred
    d = router.route("nova", prompt_tokens=100)
    assert d.model_id == "qwen3.5-4b-local" and d.reason == "preferred"
    # rex: structured output needed -> local-deep has it
    d = router.route("rex", prompt_tokens=1000)
    assert d.model_id == "qwen3.5-9b-local" and d.reason == "preferred"
    # lyra: explicit cloud-pro override
    d = router.route("lyra", prompt_tokens=100)
    assert d.model_id == "cloud-pro" and d.reason == "override"
    # huge prompt forces nova down the fallback chain to cloud (128k)
    d = router.route("nova", prompt_tokens=100000)
    assert d.tier == "cloud" and d.reason == "fallback:cloud"


def test_fallback_when_preferred_lacks_capability():
    policies = default_policies()
    policies["nova"] = PersonaModelPolicy(
        "nova", preferred_tier="local-fast",
        required_capabilities=frozenset({"structured_output"}),
        fallbacks=("local-deep", "cloud"))
    router = ModelRouter(policies)
    d = router.route("nova", prompt_tokens=10)
    assert d.model_id == "qwen3.5-9b-local" and d.reason == "fallback:local-deep"


def test_best_effort_degraded_when_nothing_meets():
    policies = {"solo": PersonaModelPolicy(
        "solo", preferred_tier="local-fast",
        required_capabilities=frozenset({"structured_output"}),
        fallbacks=())}
    router = ModelRouter(policies)
    d = router.route("solo", prompt_tokens=10)
    assert d.reason == "best_effort" and "structured_output" in d.degraded
    assert d.model_id == "qwen3.5-4b-local"


def test_policy_validation():
    _raises(lambda: PersonaModelPolicy("", preferred_tier="cloud"))
    _raises(lambda: PersonaModelPolicy("x", preferred_tier="quantum"))
    _raises(lambda: PersonaModelPolicy("x", required_capabilities=frozenset({"telepathy"})))
    _raises(lambda: PersonaModelPolicy("x", model_override="no-such-model"))
    _raises(lambda: PersonaModelPolicy("x", fallbacks=("quantum",)))
    router = ModelRouter(default_policies())
    _raises(lambda: router.route("ghost"))


def test_turn_plan_routes_each_persona():
    router = ModelRouter(default_policies())
    plan = router.route_turn_plan([("nova", 50), ("rex", 2000), ("lyra", 300)])
    assert [d.model_id for d in plan] == [
        "qwen3.5-4b-local", "qwen3.5-9b-local", "cloud-pro"]


def test_ledger_costs_caps_and_budgets():
    router = ModelRouter(default_policies())
    ticks = iter([0.0, 0.25, 1.0, 1.5])
    ledger = UsageLedger(router, budgets_usd={"lyra": 0.001},
                         clock=lambda: next(ticks))
    # lyra on cloud-pro: 1000 tokens * $0.004/1k = $0.004 > $0.001 budget
    result, rec = ledger.measure("lyra", 600, 400, lambda d: f"used {d.model_id}")
    assert result == "used cloud-pro"
    assert rec.cost_usd == 0.004 and rec.latency_ms == 250.0
    # nova local is free
    rec2 = ledger.record("nova", prompt_tokens=100, completion_tokens=50,
                         latency_ms=12.0)
    assert rec2.cost_usd == 0.0
    summary = ledger.summary()
    assert summary["calls"] == 2 and summary["total_tokens"] == 1150
    assert summary["total_cost_usd"] == 0.004
    assert summary["by_tier"]["cloud"]["tokens"] == 1000
    assert summary["over_budget"] == ["lyra"]

    # per-turn token cap enforced (nova cap 4096)
    _raises(lambda: ledger.record("nova", prompt_tokens=5000,
                                  completion_tokens=1, latency_ms=1.0))
    _raises(lambda: ledger.record("nova", prompt_tokens=-1,
                                  completion_tokens=0, latency_ms=1.0))


def main():
    test_registry_tiers_and_capabilities()
    test_routing_preferred_override_fallback()
    test_fallback_when_preferred_lacks_capability()
    test_best_effort_degraded_when_nothing_meets()
    test_policy_validation()
    test_turn_plan_routes_each_persona()
    test_ledger_costs_caps_and_budgets()
    print("APEX2-008_OK: per-persona models route fast/deep/cloud with fallbacks and budgets")


if __name__ == "__main__":
    main()
