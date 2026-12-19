"""Per-persona model override routing (APEX2-008, Pillar 1).

One group chat, many brains: a fast 4B persona answers smalltalk, a
deep 9B persona reasons over architecture, and a cloud persona
writes the long-form copy — selected per persona, per turn, without
the user thinking about it. This module is the routing layer:

* ``ModelTier`` registry (local-fast / local-deep / cloud) with
  capability requirements (streaming, tools, structured output,
  context window) and per-token costs.
* ``PersonaModelPolicy`` — a persona's tier preference, explicit
  model override, required capabilities, token budgets, and an
  ordered fallback chain.
* ``ModelRouter`` resolves (persona, required capabilities, prompt
  size) to a concrete model: explicit override wins when it meets
  the requirements, otherwise the preferred tier with fallbacks,
  degrading gracefully (smaller context / no tools) only along the
  declared chain — never silently to an unapproved backend.
* ``UsageLedger`` records routed calls (tokens, cost, latency via an
  injectable clock) with per-persona and per-tier rollups so a
  budget detonation by one chatty persona is visible immediately.

No network: routing decisions and accounting only; actual provider
calls stay with the APEX provider adapters.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Sequence

TOKEN = "APEX2-008_OK"


class PersonaModelError(ValueError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    tier: str
    context_length: int
    supports_streaming: bool = True
    supports_tools: bool = False
    supports_structured_output: bool = False
    cost_per_1k_tokens: float = 0.0   # USD; 0 = local/free
    latency_hint: str = "fast"

    def meets(self, required: frozenset, min_context: int = 0) -> bool:
        if self.context_length < min_context:
            return False
        caps = {
            "streaming": self.supports_streaming,
            "tools": self.supports_tools,
            "structured_output": self.supports_structured_output,
        }
        return all(caps.get(req, False) for req in required)


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "qwen3.5-4b-local": ModelSpec(
        "qwen3.5-4b-local", "local-fast", 32768,
        supports_streaming=True, supports_tools=True,
        cost_per_1k_tokens=0.0, latency_hint="fast"),
    "qwen3.5-9b-local": ModelSpec(
        "qwen3.5-9b-local", "local-deep", 65536,
        supports_streaming=True, supports_tools=True,
        supports_structured_output=True,
        cost_per_1k_tokens=0.0, latency_hint="slow"),
    "cloud-pro": ModelSpec(
        "cloud-pro", "cloud", 128000,
        supports_streaming=True, supports_tools=True,
        supports_structured_output=True,
        cost_per_1k_tokens=0.004, latency_hint="medium"),
    "cloud-mini": ModelSpec(
        "cloud-mini", "cloud", 32768,
        supports_streaming=True, supports_tools=False,
        cost_per_1k_tokens=0.0006, latency_hint="fast"),
}

TIERS = ("local-fast", "local-deep", "cloud")


def models_for_tier(tier: str) -> list[ModelSpec]:
    if tier not in TIERS:
        raise PersonaModelError(f"unknown tier {tier!r}; choose from {list(TIERS)}")
    return sorted((m for m in MODEL_REGISTRY.values() if m.tier == tier),
                  key=lambda m: m.model_id)


@dataclass(frozen=True)
class PersonaModelPolicy:
    persona_id: str
    preferred_tier: str = "local-fast"
    model_override: str | None = None
    required_capabilities: frozenset = frozenset()
    min_context: int = 0
    fallbacks: tuple = ()            # tier names, in order
    max_tokens_per_turn: int | None = None

    def __post_init__(self):
        if not str(self.persona_id).strip():
            raise PersonaModelError("persona_id must be non-empty")
        if self.preferred_tier not in TIERS:
            raise PersonaModelError(f"unknown preferred_tier {self.preferred_tier!r}")
        unknown_caps = set(self.required_capabilities) - {
            "streaming", "tools", "structured_output"}
        if unknown_caps:
            raise PersonaModelError(f"unknown capabilities {sorted(unknown_caps)}")
        for tier in self.fallbacks:
            if tier not in TIERS:
                raise PersonaModelError(f"unknown fallback tier {tier!r}")
        if self.model_override is not None and self.model_override not in MODEL_REGISTRY:
            raise PersonaModelError(f"unknown override model {self.model_override!r}")


@dataclass(frozen=True)
class RouteDecision:
    persona_id: str
    model_id: str
    tier: str
    reason: str                      # override | preferred | fallback:<tier>
    degraded: tuple = ()             # requirements relaxed (usually empty)

    def to_dict(self) -> dict:
        return {"persona_id": self.persona_id, "model_id": self.model_id,
                "tier": self.tier, "reason": self.reason,
                "degraded": list(self.degraded)}


class ModelRouter:
    def __init__(self, policies: Mapping[str, PersonaModelPolicy],
                 registry: Mapping[str, ModelSpec] | None = None):
        self._policies = dict(policies)
        self._registry = dict(registry or MODEL_REGISTRY)

    def policy_for(self, persona_id: str) -> PersonaModelPolicy:
        try:
            return self._policies[persona_id]
        except KeyError:
            raise PersonaModelError(f"no model policy for persona {persona_id!r}") from None

    def _tier_models(self, tier: str) -> list[ModelSpec]:
        return sorted((m for m in self._registry.values() if m.tier == tier),
                      key=lambda m: m.model_id)

    def _first_meeting(self, tier: str, required: frozenset, min_context: int):
        for model in self._tier_models(tier):
            if model.meets(required, min_context):
                return model
        return None

    def route(self, persona_id: str, *, prompt_tokens: int = 0,
              required: Iterable[str] | None = None) -> RouteDecision:
        policy = self.policy_for(persona_id)
        needed = frozenset(required) if required is not None else policy.required_capabilities
        min_context = max(policy.min_context, int(prompt_tokens or 0))

        # 1. Explicit override, if it can actually do the job.
        if policy.model_override is not None:
            override = self._registry[policy.model_override]
            if override.meets(needed, min_context):
                return RouteDecision(persona_id, override.model_id,
                                     override.tier, "override")

        # 2. Preferred tier, then declared fallbacks in order.
        chain = [policy.preferred_tier, *policy.fallbacks]
        for idx, tier in enumerate(chain):
            model = self._first_meeting(tier, needed, min_context)
            if model is not None:
                reason = "preferred" if idx == 0 else f"fallback:{tier}"
                return RouteDecision(persona_id, model.model_id, tier, reason)

        # 3. Last resort: best-effort in the preferred tier ignoring
        #    capability requirements, explicitly flagged degraded.
        candidates = self._tier_models(policy.preferred_tier)
        if not candidates:
            raise PersonaModelError(f"no models registered for tier {policy.preferred_tier!r}")
        degraded = tuple(sorted(needed - {
            "streaming", "tools", "structured_output"}))
        relaxed = []
        if min_context and candidates[0].context_length < min_context:
            relaxed.append(f"context<{min_context}")
        relaxed.extend(sorted(needed))
        model = max(candidates, key=lambda m: m.context_length)
        return RouteDecision(persona_id, model.model_id, model.tier,
                             "best_effort", tuple(relaxed))

    def route_turn_plan(self, turns: Sequence[tuple[str, int]]) -> list[RouteDecision]:
        """Route a whole crosstalk turn: [(persona_id, prompt_tokens), ...]."""
        return [self.route(pid, prompt_tokens=tokens) for pid, tokens in turns]


@dataclass
class UsageRecord:
    persona_id: str
    model_id: str
    tier: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float
    at: float = field(default_factory=time.time)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        return {"persona_id": self.persona_id, "model_id": self.model_id,
                "tier": self.tier, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cost_usd": round(self.cost_usd, 6),
                "latency_ms": round(self.latency_ms, 3), "at": self.at}


class UsageLedger:
    """Per-persona usage accounting with budget tripwires."""

    def __init__(self, router: ModelRouter, *, budgets_usd: Mapping[str, float] | None = None,
                 clock: Callable[[], float] | None = None):
        self.router = router
        self.budgets = dict(budgets_usd or {})
        self._clock = clock or time.perf_counter
        self.records: list[UsageRecord] = []

    def record(self, persona_id: str, *, prompt_tokens: int,
               completion_tokens: int, latency_ms: float,
               decision: RouteDecision | None = None,
               model_id: str | None = None) -> UsageRecord:
        if prompt_tokens < 0 or completion_tokens < 0:
            raise PersonaModelError("token counts must be >= 0")
        policy = self.router.policy_for(persona_id)
        if (policy.max_tokens_per_turn is not None
                and prompt_tokens + completion_tokens > policy.max_tokens_per_turn):
            raise PersonaModelError(
                f"{persona_id!r} exceeded per-turn token cap "
                f"({prompt_tokens + completion_tokens} > {policy.max_tokens_per_turn})")
        resolved = decision or self.router.route(persona_id, prompt_tokens=prompt_tokens)
        mid = model_id or resolved.model_id
        spec = MODEL_REGISTRY.get(mid)
        if spec is None:
            raise PersonaModelError(f"unknown model {mid!r}")
        cost = (prompt_tokens + completion_tokens) / 1000.0 * spec.cost_per_1k_tokens
        record = UsageRecord(persona_id=persona_id, model_id=mid, tier=spec.tier,
                             prompt_tokens=int(prompt_tokens),
                             completion_tokens=int(completion_tokens),
                             cost_usd=cost, latency_ms=float(latency_ms),
                             at=time.time())
        self.records.append(record)
        return record

    def measure(self, persona_id: str, prompt_tokens: int, completion_tokens: int,
                fn: Callable[[RouteDecision], Any]) -> tuple[Any, UsageRecord]:
        """Run fn(decision), timing it, and ledger the call."""
        decision = self.router.route(persona_id, prompt_tokens=prompt_tokens)
        start = self._clock()
        result = fn(decision)
        latency_ms = (self._clock() - start) * 1000.0
        record = self.record(persona_id, prompt_tokens=prompt_tokens,
                              completion_tokens=completion_tokens,
                              latency_ms=latency_ms, decision=decision)
        return result, record

    def over_budget(self) -> list[str]:
        overspent = []
        for persona_id, cap in self.budgets.items():
            spent = sum(r.cost_usd for r in self.records if r.persona_id == persona_id)
            if spent > cap:
                overspent.append(persona_id)
        return sorted(overspent)

    def summary(self) -> dict:
        by_persona: dict[str, dict] = {}
        by_tier: dict[str, dict] = {}
        for r in self.records:
            for bucket, key in ((by_persona, r.persona_id), (by_tier, r.tier)):
                slot = bucket.setdefault(key, {"calls": 0, "tokens": 0, "cost_usd": 0.0})
                slot["calls"] += 1
                slot["tokens"] += r.total_tokens
                slot["cost_usd"] = round(slot["cost_usd"] + r.cost_usd, 6)
        return {"calls": len(self.records),
                "total_tokens": sum(r.total_tokens for r in self.records),
                "total_cost_usd": round(sum(r.cost_usd for r in self.records), 6),
                "by_persona": by_persona, "by_tier": by_tier,
                "over_budget": self.over_budget()}


def default_policies() -> dict[str, PersonaModelPolicy]:
    """Starter roster: fast chatter, deep reasoner, cloud writer."""
    return {
        "nova": PersonaModelPolicy(
            "nova", preferred_tier="local-fast",
            fallbacks=("local-deep", "cloud"), max_tokens_per_turn=4096),
        "rex": PersonaModelPolicy(
            "rex", preferred_tier="local-deep",
            required_capabilities=frozenset({"structured_output"}),
            fallbacks=("cloud",), max_tokens_per_turn=16384),
        "lyra": PersonaModelPolicy(
            "lyra", preferred_tier="cloud", model_override="cloud-pro",
            required_capabilities=frozenset({"streaming"}),
            fallbacks=("local-deep", "local-fast")),
    }


__all__ = [
    "PersonaModelError", "ModelSpec", "PersonaModelPolicy", "RouteDecision",
    "ModelRouter", "UsageRecord", "UsageLedger", "default_policies",
    "MODEL_REGISTRY", "TIERS", "models_for_tier", "TOKEN",
]
