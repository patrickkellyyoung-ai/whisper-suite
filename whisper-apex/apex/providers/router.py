"""APEX-022: provider/model router.

Chooses *which* provider+model should serve a request. Hard constraints first,
then preferences:

Hard constraints (a candidate failing any is rejected, with the reason recorded):
  * **tools** - a request that needs tool calls is NEVER routed to a model whose
    capabilities say ``supports_tools`` is false or are unknown.
  * context length, streaming, structured output and vision requirements.
  * **privacy** - ``privacy_policy="local_only"`` rejects every non-local model;
    private data (``data_class="private"``) rejects non-local models unless the
    provider is named in ``cloud_allowlist``.
  * **health** - providers whose circuit is DOWN are rejected; DEGRADED ones
    stay eligible but are ranked last-resort.
Preferences (ranking among the survivors): local-first under ``local_preferred``
and ``local_only``, then caller-preferred providers/models in order, then
provider priority, with a fully deterministic tie-break (name, model).

Everything the router decides is explained: ``RouteDecision.rejected`` lists
every excluded candidate with all of its reasons, and failure raises
``NoEligibleProviderError`` carrying that same list.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence

from apex.contracts import ApexError, ChatMessage, ProviderCapabilities

PRIVACY_POLICIES = ("local_only", "local_preferred", "cloud_allowed")
DATA_CLASSES = ("public", "private")
HEALTHY, DEGRADED, DOWN = "HEALTHY", "DEGRADED", "DOWN"


class NoEligibleProviderError(ApexError):
    """No candidate satisfies the request; ``rejected`` explains every exclusion."""

    def __init__(self, rejected: list, request: "RouteRequest"):
        lines = "; ".join(f"{r.provider}/{r.model}: {', '.join(r.reasons)}" for r in rejected) or "no candidates registered"
        super().__init__("NO_ELIGIBLE_PROVIDER", f"no eligible provider for request ({lines})", recoverable=True)
        self.rejected = rejected
        self.request = request


@dataclass(frozen=True)
class RouteCandidate:
    provider: str
    model: str
    capabilities: Optional[ProviderCapabilities]
    priority: int = 100  # lower = more preferred

    @property
    def key(self) -> tuple:
        return (self.provider, self.model)

    @property
    def is_local(self) -> bool:
        return bool(self.capabilities.is_local) if self.capabilities is not None else False


@dataclass(frozen=True)
class RouteRequest:
    needs_tools: bool = False
    needs_streaming: bool = False
    needs_structured_output: bool = False
    needs_vision: bool = False
    min_context: int = 0
    data_class: str = "public"
    privacy_policy: str = "local_preferred"
    cloud_allowlist: frozenset = frozenset()
    preferred_providers: tuple = ()
    preferred_models: tuple = ()
    exclude: frozenset = frozenset()  # provider names or (provider, model) pairs already tried

    def __post_init__(self) -> None:
        if self.privacy_policy not in PRIVACY_POLICIES:
            raise ApexError("INVALID_ROUTE_REQUEST", f"privacy_policy must be one of {PRIVACY_POLICIES}, got {self.privacy_policy!r}")
        if self.data_class not in DATA_CLASSES:
            raise ApexError("INVALID_ROUTE_REQUEST", f"data_class must be one of {DATA_CLASSES}, got {self.data_class!r}")
        if not isinstance(self.min_context, int) or isinstance(self.min_context, bool) or self.min_context < 0:
            raise ApexError("INVALID_ROUTE_REQUEST", f"min_context must be a non-negative int, got {self.min_context!r}")

    @classmethod
    def from_messages(cls, messages: Sequence[ChatMessage], **kw: Any) -> "RouteRequest":
        """Classify the conversation (same detector the fallback executor uses) and set ``data_class``."""
        from apex.providers.fallback import classify_messages  # noqa: PLC0415 - avoid import cycle at module load
        kw.setdefault("data_class", classify_messages(list(messages)))
        return cls(**kw)


@dataclass(frozen=True)
class Rejection:
    provider: str
    model: str
    reasons: tuple


@dataclass
class RouteDecision:
    chosen: RouteCandidate
    ranked: list = field(default_factory=list)  # best first; use as a fallback chain
    rejected: list = field(default_factory=list)
    scores: dict = field(default_factory=dict)

    def explain(self) -> str:
        out = [f"chosen: {self.chosen.provider}/{self.chosen.model} (score {self.scores[self.chosen.key]:.0f})"]
        out += [f"  rank {i}: {c.provider}/{c.model} score {self.scores[c.key]:.0f}" for i, c in enumerate(self.ranked)]
        out += [f"  rejected {r.provider}/{r.model}: {'; '.join(r.reasons)}" for r in self.rejected]
        return "\n".join(out)


class HealthTracker:
    """Per-provider circuit breaker. DOWN after ``failure_threshold`` consecutive failures;
    after ``cooldown_s`` it becomes DEGRADED (a probe is allowed); a success resets to HEALTHY."""

    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 30.0, *, clock: Callable[[], float] = time.monotonic):
        if failure_threshold < 1 or cooldown_s < 0:
            raise ApexError("INVALID_HEALTH_CONFIG", "failure_threshold must be >= 1 and cooldown_s >= 0")
        self.failure_threshold, self.cooldown_s, self._clock = failure_threshold, cooldown_s, clock
        self._fails: dict = {}
        self._opened_at: dict = {}
        self._latency: dict = {}

    def record_success(self, provider: str, latency_ms: float = 0.0) -> None:
        self._fails[provider] = 0
        self._opened_at.pop(provider, None)
        prev = self._latency.get(provider)
        self._latency[provider] = float(latency_ms) if prev is None else 0.7 * prev + 0.3 * float(latency_ms)

    def record_failure(self, provider: str) -> None:
        n = self._fails.get(provider, 0) + 1
        self._fails[provider] = n
        if n >= self.failure_threshold:
            self._opened_at[provider] = self._clock()  # (re)open: a failed probe restarts the cooldown

    def state(self, provider: str) -> str:
        opened = self._opened_at.get(provider)
        if opened is not None:
            return DOWN if self._clock() - opened < self.cooldown_s else DEGRADED
        return DEGRADED if self._fails.get(provider, 0) > 0 else HEALTHY

    def latency_ms(self, provider: str) -> Optional[float]:
        return self._latency.get(provider)


def candidates_from_registry(registry: Any, priorities: Optional[dict] = None) -> list:
    """Build candidates from an ``apex.providers.capabilities.ProviderCapabilityRegistry``."""
    pri = priorities or {}
    return [RouteCandidate(e.provider_name, e.model_id, e.capabilities, pri.get(e.provider_name, 100))
            for e in registry.all_entries()]


class ProviderRouter:
    def __init__(self, candidates: Iterable[RouteCandidate], health: Optional[HealthTracker] = None):
        self._candidates = list(candidates)
        seen = set()
        for c in self._candidates:
            if c.key in seen:
                raise ApexError("DUPLICATE_CANDIDATE", f"candidate {c.provider}/{c.model} registered twice")
            seen.add(c.key)
        self.health = health or HealthTracker()

    @property
    def candidates(self) -> list:
        return list(self._candidates)

    def _reasons(self, c: RouteCandidate, req: RouteRequest) -> list:
        r = []
        caps = c.capabilities
        if c.provider in req.exclude or c.key in req.exclude:
            r.append("excluded by caller (already tried)")
        if caps is None:
            if req.needs_tools:
                r.append("capabilities unknown: cannot prove tool support")
            r.append("capabilities unknown")
        else:
            if req.needs_tools and not caps.supports_tools:
                r.append("model does not support tools")
            if req.needs_streaming and not caps.supports_streaming:
                r.append("model does not support streaming")
            if req.needs_structured_output and not caps.supports_structured_output:
                r.append("model does not support structured output")
            if req.needs_vision and not caps.supports_vision:
                r.append("model does not support vision")
            if caps.context_length < req.min_context:
                r.append(f"context {caps.context_length} < required {req.min_context}")
        if not c.is_local:
            if req.privacy_policy == "local_only":
                r.append("privacy policy local_only forbids cloud providers")
            elif req.data_class == "private" and c.provider not in req.cloud_allowlist:
                r.append("private data may not leave the machine (provider not in cloud_allowlist)")
        if self.health.state(c.provider) == DOWN:
            r.append("provider health is DOWN (circuit open)")
        return r

    def _score(self, c: RouteCandidate, req: RouteRequest) -> float:
        s = 1000.0 - c.priority
        if c.is_local and req.privacy_policy in ("local_only", "local_preferred"):
            s += 500
        if c.provider in req.preferred_providers:
            s += 300 - 20 * req.preferred_providers.index(c.provider)
        if c.model in req.preferred_models:
            s += 200 - 10 * req.preferred_models.index(c.model)
        if self.health.state(c.provider) == DEGRADED:
            s -= 400
        lat = self.health.latency_ms(c.provider)
        if lat is not None:
            s -= min(150.0, lat / 50.0)
        return s

    def route(self, request: Optional[RouteRequest] = None) -> RouteDecision:
        req = request or RouteRequest()
        rejected, eligible = [], []
        for c in self._candidates:
            reasons = self._reasons(c, req)
            if reasons:
                rejected.append(Rejection(c.provider, c.model, tuple(dict.fromkeys(reasons))))
            else:
                eligible.append(c)
        if not eligible:
            raise NoEligibleProviderError(rejected, req)
        scores = {c.key: self._score(c, req) for c in eligible}
        ranked = sorted(eligible, key=lambda c: (-scores[c.key], c.priority, c.provider, c.model))
        return RouteDecision(chosen=ranked[0], ranked=ranked, rejected=rejected, scores=scores)


__all__ = ["DATA_CLASSES", "DEGRADED", "DOWN", "HEALTHY", "HealthTracker", "NoEligibleProviderError",
           "PRIVACY_POLICIES", "ProviderRouter", "Rejection", "RouteCandidate", "RouteDecision", "RouteRequest",
           "candidates_from_registry"]
