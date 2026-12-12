"""Goal decomposition planner producing structured tasks with observable acceptance criteria."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class PlannedTask:
    id: str
    title: str
    depends_on: List[str] = field(default_factory=list)
    acceptance_criteria: List[str] = field(default_factory=list)


def decompose_goal(goal: str) -> List[PlannedTask]:
    """Decompose a high-level user goal into concrete tasks with explicit acceptance criteria."""
    cleaned = goal.strip()
    if not cleaned:
        raise ValueError("Goal must be a non-empty string")

    raw_parts = [
        p.strip(" .")
        for p in re.split(r"\s*(?:;|->|\bthen\b|\band\b)\s*", cleaned, flags=re.IGNORECASE)
        if p.strip(" .")
    ]
    if not raw_parts:
        raw_parts = [cleaned]

    tasks: List[PlannedTask] = []
    prev_id: str | None = None
    for idx, part in enumerate(raw_parts, start=1):
        tid = f"task-{idx:02d}"
        deps = [prev_id] if prev_id is not None else []
        criteria = [
            f"Artifact or state change for '{part}' exists and is verifiable on disk or via API.",
            f"Automated check for '{tid}' exits with code 0.",
        ]
        tasks.append(
            PlannedTask(
                id=tid,
                title=part,
                depends_on=deps,
                acceptance_criteria=criteria,
            )
        )
        prev_id = tid
    return tasks
