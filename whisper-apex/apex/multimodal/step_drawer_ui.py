"""Interactive task checklist and live step-progress drawer model (APEX2-101).

``StepDrawer`` holds an ordered list of steps. Each step moves through a fixed
state machine, so the drawer can never show an impossible history:

    pending -> running -> done | failed
    pending -> skipped
    failed  -> running          (retry)
    done    -> pending          (user un-ticks a step)

``progress()`` reports completed work as a share of steps that are not skipped.
``render_html()`` produces the drawer markup with every user-supplied label
escaped, so a step title cannot inject markup into the Studio page.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, replace
from typing import Iterable

PENDING, RUNNING, DONE, FAILED, SKIPPED = "pending", "running", "done", "failed", "skipped"

ALLOWED: dict[str, frozenset[str]] = {
    PENDING: frozenset({RUNNING, SKIPPED, DONE}),
    RUNNING: frozenset({DONE, FAILED}),
    DONE: frozenset({PENDING}),
    FAILED: frozenset({RUNNING}),
    SKIPPED: frozenset({PENDING}),
}
STATUSES = frozenset(ALLOWED)


class StepError(ValueError):
    """Raised for unknown steps or illegal state transitions."""


@dataclass(frozen=True)
class Step:
    step_id: str
    title: str
    status: str = PENDING
    detail: str = ""


class StepDrawer:
    def __init__(self, steps: Iterable[tuple[str, str]]) -> None:
        self._steps: list[Step] = []
        seen: set[str] = set()
        for step_id, title in steps:
            if not step_id or not title or not title.strip():
                raise StepError("every step needs an id and a title")
            if step_id in seen:
                raise StepError(f"duplicate step id {step_id!r}")
            seen.add(step_id)
            self._steps.append(Step(step_id, title.strip()))
        if not self._steps:
            raise StepError("a drawer needs at least one step")

    def steps(self) -> list[Step]:
        return list(self._steps)

    def get(self, step_id: str) -> Step:
        for step in self._steps:
            if step.step_id == step_id:
                return step
        raise StepError(f"no step {step_id!r}")

    def move(self, step_id: str, new_status: str, detail: str = "") -> Step:
        """Apply one transition. Illegal moves raise and change nothing."""
        if new_status not in STATUSES:
            raise StepError(f"unknown status {new_status!r}")
        index = self._index(step_id)
        current = self._steps[index]
        if new_status not in ALLOWED[current.status]:
            raise StepError(
                f"cannot move {step_id!r} from {current.status} to {new_status}")
        updated = replace(current, status=new_status, detail=detail or current.detail)
        self._steps[index] = updated
        return updated

    def toggle(self, step_id: str) -> Step:
        """Tick or un-tick a step: pending/running/failed/skipped -> done, done -> pending."""
        current = self.get(step_id)
        if current.status == DONE:
            return self.move(step_id, PENDING)
        if current.status == PENDING:
            return self.move(step_id, DONE)
        raise StepError(f"cannot toggle a {current.status} step")

    def _index(self, step_id: str) -> int:
        for i, step in enumerate(self._steps):
            if step.step_id == step_id:
                return i
        raise StepError(f"no step {step_id!r}")

    def progress(self) -> float:
        """Percent complete over steps that are not skipped. Empty set returns 100.0."""
        counted = [s for s in self._steps if s.status != SKIPPED]
        if not counted:
            return 100.0
        done = sum(1 for s in counted if s.status == DONE)
        return 100.0 * done / len(counted)

    def is_complete(self) -> bool:
        return all(s.status in (DONE, SKIPPED) for s in self._steps)

    def render_html(self) -> str:
        items = []
        for step in self._steps:
            detail = (f'<span class="step-detail">{html.escape(step.detail)}</span>'
                      if step.detail else "")
            items.append(
                f'<li class="step step-{step.status}" data-id="{html.escape(step.step_id)}">'
                f'<span class="step-title">{html.escape(step.title)}</span>'
                f'<span class="step-status">{step.status}</span>{detail}</li>'
            )
        return (
            f'<section class="step-drawer" aria-label="progress {self.progress():.0f}%">'
            f'<div class="step-progress" style="width:{self.progress():.0f}%"></div>'
            f'<ol>{"".join(items)}</ol></section>'
        )
