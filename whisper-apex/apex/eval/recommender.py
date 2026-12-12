"""Safe improvement recommendation engine for Whisper APEX evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence


@dataclass(frozen=True)
class EvalMetric:
    name: str
    current: float
    baseline: float
    higher_is_better: bool = True


@dataclass(frozen=True)
class Recommendation:
    id: str
    title: str
    rationale: str
    risk_level: str
    requires_approval: bool
    expected_gain: float


def recommend_improvements(
    metrics: Sequence[EvalMetric],
    min_regression: float = 0.02,
) -> List[Recommendation]:
    """Generate safe, approval-gated improvement recommendations from eval regressions."""
    recs: List[Recommendation] = []
    for idx, m in enumerate(metrics, start=1):
        delta = (m.baseline - m.current) if m.higher_is_better else (m.current - m.baseline)
        if delta <= min_regression:
            continue

        risk = "high" if delta >= 0.15 else "medium" if delta >= 0.05 else "low"
        recs.append(
            Recommendation(
                id=f"rec-{idx:02d}",
                title=f"Address regression in {m.name}",
                rationale=(
                    f"Metric '{m.name}' regressed by {delta:.4f} "
                    f"(current={m.current:.4f}, baseline={m.baseline:.4f})."
                ),
                risk_level=risk,
                requires_approval=risk in ("medium", "high"),
                expected_gain=round(delta, 4),
            )
        )
    recs.sort(key=lambda r: r.expected_gain, reverse=True)
    return recs
