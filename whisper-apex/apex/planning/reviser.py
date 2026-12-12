"""Dynamic plan revision engine preserving completed history and versioning revisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence


@dataclass(frozen=True)
class PlanStep:
    id: str
    title: str
    status: str = "pending"


@dataclass(frozen=True)
class PlanVersion:
    version: int
    steps: List[PlanStep]
    reason: str = ""


def revise_plan(
    current: PlanVersion,
    new_remaining_steps: Sequence[PlanStep],
    reason: str,
) -> PlanVersion:
    """Revise remaining plan steps while preserving all completed history."""
    completed = [s for s in current.steps if s.status in ("completed", "done")]
    completed_ids = {s.id for s in completed}
    remaining = [s for s in new_remaining_steps if s.id not in completed_ids]
    return PlanVersion(
        version=current.version + 1,
        steps=completed + remaining,
        reason=reason,
    )
