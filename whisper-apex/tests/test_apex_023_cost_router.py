"""APEX-023: cost math, eligibility gates, and deterministic route selection."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.providers.cost_router import CostRouter, ProviderCost  # noqa: E402


def test_selects_lowest_cost_eligible_route_with_auditable_math():
    expensive = ProviderCost("cloud-a", "model-x", input_per_million=2.0,
                             output_per_million=8.0)
    cheap = ProviderCost("cloud-b", "model-y", input_per_million=0.5,
                         output_per_million=1.0)
    router = CostRouter([expensive, cheap])
    chosen = router.choose(100_000, 50_000)
    assert (chosen.provider, chosen.model) == ("cloud-b", "model-y")
    assert chosen.prompt_cost == pytest.approx(0.05)
    assert chosen.completion_cost == pytest.approx(0.05)
    assert chosen.total_cost == pytest.approx(0.10)
    explanation = router.explain(100_000, 50_000)
    assert explanation["selected"]["total_cost"] == pytest.approx(0.10)
    assert "prompt cost = 100000/1,000,000 * 0.5 USD" in explanation["selected"]["assumptions"]


def test_vram_unavailable_and_latency_constraints_exclude_routes():
    too_large = ProviderCost("local", "big", is_local=True, vram_mb=9000,
                             available_vram_mb=7000, tokens_per_second=10)
    slow = ProviderCost("slow", "remote", input_per_million=0.01,
                        tokens_per_second=1, available=True)
    fast = ProviderCost("fast", "remote", input_per_million=0.2,
                        tokens_per_second=100)
    router = CostRouter([too_large, slow, fast], max_vram_mb=8000,
                        max_estimated_seconds=5)
    ranked = router.rank(20, 5)
    assert ranked[0].provider == "fast"
    assert ranked[0].eligible is True
    large = next(item for item in ranked if item.provider == "local")
    assert large.eligible is False
    assert any("available 7000 MB" in reason for reason in large.reasons)
    assert any("route limit 8000 MB" in reason for reason in large.reasons)
    assert next(item for item in ranked if item.provider == "slow").eligible is False


def test_local_compute_cost_uses_explicit_rate_and_throughput():
    local = ProviderCost("local", "cpu", is_local=True, tokens_per_second=50,
                         compute_hourly_rate=2.0)
    estimate = CostRouter([local]).estimate(local, 100, 50)
    assert estimate.estimated_seconds == pytest.approx(3.0)
    assert estimate.compute_cost == pytest.approx(3 / 3600 * 2.0)
    assert estimate.total_cost == pytest.approx(estimate.compute_cost)
    assert any("150 tokens / 50 tokens/s" in line for line in estimate.assumptions)


def test_no_eligible_provider_reports_reasons_and_invalid_inputs_fail():
    unavailable = ProviderCost("offline", "model", available=False)
    with pytest.raises(ValueError, match="provider marked unavailable"):
        CostRouter([unavailable]).choose(10, 10)
    with pytest.raises(ValueError, match="non-negative"):
        CostRouter([unavailable]).estimate(unavailable, -1, 0)
    with pytest.raises(ValueError, match="input_per_million"):
        ProviderCost("bad", "model", input_per_million=-1)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("APEX-023_COST_ROUTER_TESTS_OK")
    raise SystemExit(rc)
