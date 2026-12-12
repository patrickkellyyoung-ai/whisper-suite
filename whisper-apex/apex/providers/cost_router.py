"""Transparent cost estimates and eligible-provider routing (APEX-023)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class ProviderCost:
    """Pricing/capacity inputs for one provider-model route.

    Cloud prices are currency units per million prompt/completion tokens.
    Local routes convert estimated compute time to cost using an explicitly
    supplied hourly rate; when the rate is zero, the route is still ranked by
    compute cost (zero currency) and reports that assumption.
    """
    provider: str
    model: str
    input_per_million: float = 0.0
    output_per_million: float = 0.0
    is_local: bool = False
    vram_mb: float = 0.0
    available_vram_mb: float | None = None
    tokens_per_second: float | None = None
    compute_hourly_rate: float = 0.0
    available: bool = True

    def __post_init__(self):
        for key in ("input_per_million", "output_per_million", "vram_mb", "compute_hourly_rate"):
            value = float(getattr(self, key))
            if value < 0:
                raise ValueError(f"{key} must be non-negative")
        if self.tokens_per_second is not None and self.tokens_per_second <= 0:
            raise ValueError("tokens_per_second must be positive when provided")


@dataclass(frozen=True)
class CostEstimate:
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    prompt_cost: float
    completion_cost: float
    compute_cost: float
    total_cost: float
    estimated_seconds: float | None
    eligible: bool
    reasons: tuple[str, ...]
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["reasons"] = list(self.reasons)
        result["assumptions"] = list(self.assumptions)
        return result


class CostRouter:
    """Estimate route cost and choose the cheapest candidate that fits."""

    def __init__(self, candidates: Iterable[ProviderCost] = (), *,
                 currency: str = "USD", max_vram_mb: float | None = None,
                 max_estimated_seconds: float | None = None):
        self.candidates = list(candidates)
        self.currency = currency.upper()
        self.max_vram_mb = max_vram_mb
        self.max_estimated_seconds = max_estimated_seconds

    def estimate(self, candidate: ProviderCost, prompt_tokens: int,
                 completion_tokens: int) -> CostEstimate:
        if prompt_tokens < 0 or completion_tokens < 0:
            raise ValueError("token counts must be non-negative")
        prompt_cost = prompt_tokens / 1_000_000 * candidate.input_per_million
        completion_cost = completion_tokens / 1_000_000 * candidate.output_per_million
        total = prompt_cost + completion_cost
        seconds: float | None = None
        compute_cost = 0.0
        assumptions: list[str] = [
            f"prompt cost = {prompt_tokens}/1,000,000 * {candidate.input_per_million:g} {self.currency}",
            f"completion cost = {completion_tokens}/1,000,000 * {candidate.output_per_million:g} {self.currency}",
        ]
        reasons: list[str] = []
        if candidate.tokens_per_second:
            seconds = (prompt_tokens + completion_tokens) / candidate.tokens_per_second
            if candidate.is_local:
                compute_cost = seconds / 3600 * candidate.compute_hourly_rate
                assumptions.append(
                    f"local compute = {prompt_tokens + completion_tokens} tokens / "
                    f"{candidate.tokens_per_second:g} tokens/s * "
                    f"{candidate.compute_hourly_rate:g} {self.currency}/hour"
                )
            else:
                assumptions.append(
                    f"runtime estimate = {prompt_tokens + completion_tokens} tokens / "
                    f"{candidate.tokens_per_second:g} tokens/s"
                )
        if candidate.is_local:
            if not candidate.tokens_per_second:
                assumptions.append("local runtime cost is zero because no tokens_per_second estimate was supplied")
            if self.max_vram_mb is not None and candidate.vram_mb > self.max_vram_mb:
                reasons.append(f"estimated VRAM {candidate.vram_mb:g} MB exceeds route limit {self.max_vram_mb:g} MB")
            if candidate.available_vram_mb is not None and candidate.vram_mb > candidate.available_vram_mb:
                reasons.append(f"estimated VRAM {candidate.vram_mb:g} MB exceeds available {candidate.available_vram_mb:g} MB")
        if not candidate.available:
            reasons.append("provider marked unavailable")
        if (self.max_estimated_seconds is not None and seconds is not None
                and seconds > self.max_estimated_seconds):
            reasons.append(f"estimated runtime {seconds:.3f}s exceeds limit {self.max_estimated_seconds:g}s")
        total += compute_cost
        assumptions.append(f"total = prompt + completion + compute = {total:.12g} {self.currency}")
        return CostEstimate(candidate.provider, candidate.model, prompt_tokens,
                            completion_tokens, prompt_cost, completion_cost,
                            compute_cost, total, seconds, not reasons,
                            tuple(reasons), tuple(assumptions))

    def rank(self, prompt_tokens: int, completion_tokens: int) -> list[CostEstimate]:
        estimates = [self.estimate(item, prompt_tokens, completion_tokens)
                     for item in self.candidates]
        return sorted(estimates, key=lambda item: (not item.eligible, item.total_cost,
                                                   item.provider, item.model))

    def choose(self, prompt_tokens: int, completion_tokens: int) -> CostEstimate:
        ranked = self.rank(prompt_tokens, completion_tokens)
        eligible = [item for item in ranked if item.eligible]
        if not eligible:
            details = "; ".join(
                f"{item.provider}/{item.model}: {', '.join(item.reasons) or 'no candidate'}"
                for item in ranked
            ) or "no providers configured"
            raise ValueError(f"no eligible provider route ({details})")
        return eligible[0]

    def explain(self, prompt_tokens: int, completion_tokens: int) -> dict[str, Any]:
        ranked = self.rank(prompt_tokens, completion_tokens)
        selected = next((item for item in ranked if item.eligible), None)
        return {
            "currency": self.currency,
            "selected": selected.to_dict() if selected else None,
            "candidates": [item.to_dict() for item in ranked],
        }


__all__ = ["ProviderCost", "CostEstimate", "CostRouter"]


def main() -> int:
    local = ProviderCost("local", "qwen-local", is_local=True, vram_mb=4096,
                         available_vram_mb=8192, tokens_per_second=40,
                         compute_hourly_rate=0.12)
    cloud = ProviderCost("cloud", "fast-api", input_per_million=0.5,
                         output_per_million=1.5)
    router = CostRouter([local, cloud], max_vram_mb=8192)
    report = router.explain(1_000, 500)
    if not report["selected"] or len(report["candidates"]) != 2:
        raise RuntimeError("cost routing smoke check failed")
    print("APEX-023_COST_ROUTER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
