"""APEX-020: provider comparison harness.

Executes every configured provider against the same request set and
measures, from the real calls: response latency (mean/p95 via an injectable
clock), tool-call success (responses carrying structurally valid tool
calls), token usage (prompt/completion as reported by each response), and
error rate. Produces a JSON-serializable ``ComparisonReport`` and a
deterministic ranking (higher success, then lower p95, then name).

Providers are ``ProviderEndpoint``s from ``apex.providers.fallback``
(name/provider/model/is_local); the harness calls ``provider.generate``
directly — no fallback policy interference, so metrics reflect each
provider on its own. Clock injection keeps tests deterministic without
sleeping; production defaults to ``time.perf_counter``.
"""
from __future__ import annotations

import copy
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from apex.contracts import ChatMessage
from apex.providers.fallback import ProviderEndpoint


@dataclass
class ProviderMetrics:
    provider: str
    requests: int = 0
    successes: int = 0
    errors: int = 0
    error_rate: float = 0.0
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_call_responses: int = 0
    tool_call_successes: int = 0
    tool_call_success_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


@dataclass
class ComparisonReport:
    providers: list[ProviderMetrics] = field(default_factory=list)
    scenarios: int = 0

    def by_name(self, name: str) -> ProviderMetrics:
        for m in self.providers:
            if m.provider == name:
                return m
        raise KeyError(name)

    def ranking(self) -> list[str]:
        """Best first: success rate desc, error rate asc, p95 asc, name asc."""
        def key(m: ProviderMetrics):
            success_rate = m.successes / m.requests if m.requests else 0.0
            return (-success_rate, m.error_rate, m.p95_latency_ms, m.provider)
        return [m.provider for m in sorted(self.providers, key=key)]

    def to_dict(self) -> dict[str, Any]:
        return {"scenarios": self.scenarios,
                "providers": [m.to_dict() for m in self.providers],
                "ranking": self.ranking()}


def _valid_tool_calls(response) -> bool:
    calls = getattr(response, "tool_calls", None) or []
    if not calls:
        return False
    for call in calls:
        if not isinstance(call, dict):
            return False
        if not call.get("id") or not call.get("name"):
            return False
        args = call.get("arguments", {})
        if not isinstance(args, dict):
            return False
    return True


def compare_providers(endpoints: list[ProviderEndpoint],
                      scenarios: list[list[ChatMessage]], *,
                      tools: list[dict[str, Any]] | None = None,
                      temperature: float = 0.0, max_tokens: int = 256,
                      time_fn: Callable[[], float] = time.perf_counter,
                      repeats: int = 1) -> ComparisonReport:
    """Run every scenario against every provider and collect real metrics."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    report = ComparisonReport(scenarios=len(scenarios))
    for ep in endpoints:
        metrics = ProviderMetrics(provider=ep.name)
        latencies: list[float] = []
        for _ in range(repeats):
            for messages in scenarios:
                metrics.requests += 1
                t0 = time_fn()
                try:
                    response = ep.provider.generate(
                        ep.model, copy.deepcopy(messages),
                        tools=copy.deepcopy(tools), temperature=temperature,
                        max_tokens=max_tokens)
                except Exception:
                    metrics.errors += 1
                    latencies.append((time_fn() - t0) * 1000.0)
                    continue
                latencies.append((time_fn() - t0) * 1000.0)
                metrics.successes += 1
                metrics.prompt_tokens += int(getattr(response, "prompt_tokens", 0) or 0)
                metrics.completion_tokens += int(getattr(response, "completion_tokens", 0) or 0)
                if getattr(response, "tool_calls", None):
                    metrics.tool_call_responses += 1
                    if _valid_tool_calls(response):
                        metrics.tool_call_successes += 1
        metrics.error_rate = metrics.errors / metrics.requests if metrics.requests else 0.0
        if latencies:
            ordered = sorted(latencies)
            metrics.mean_latency_ms = statistics.mean(ordered)
            idx = min(len(ordered) - 1, int(0.95 * len(ordered)))
            metrics.p95_latency_ms = ordered[idx]
        metrics.tool_call_success_rate = (
            metrics.tool_call_successes / metrics.tool_call_responses
            if metrics.tool_call_responses else 0.0)
        report.providers.append(metrics)
    return report
