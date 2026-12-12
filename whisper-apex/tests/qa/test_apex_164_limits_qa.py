"""Resource exhaustion & budget enforcement QA suite for Whisper APEX (APEX-164)."""

from __future__ import annotations

import time
from dataclasses import dataclass


class BudgetExceededError(RuntimeError):
    """Raised when a run exceeds its configured token, step, time, or memory budget."""


@dataclass
class ResourceBudget:
    max_tokens: int
    max_steps: int
    max_duration_s: float
    max_payload_bytes: int


class BudgetEnforcer:
    """Enforces token, step, wall-clock, and payload-size budgets."""

    def __init__(self, budget: ResourceBudget) -> None:
        self.budget = budget
        self.tokens_used = 0
        self.steps_used = 0
        self.started_at = time.monotonic()

    def record_step(self, tokens: int, payload: bytes = b"") -> None:
        if len(payload) > self.budget.max_payload_bytes:
            raise BudgetExceededError(
                f"Payload size {len(payload)} exceeds max {self.budget.max_payload_bytes}"
            )
        if self.steps_used + 1 > self.budget.max_steps:
            raise BudgetExceededError(
                f"Step budget exhausted: {self.steps_used + 1} > {self.budget.max_steps}"
            )
        if self.tokens_used + tokens > self.budget.max_tokens:
            raise BudgetExceededError(
                f"Token budget exhausted: {self.tokens_used + tokens} > {self.budget.max_tokens}"
            )
        elapsed = time.monotonic() - self.started_at
        if elapsed > self.budget.max_duration_s:
            raise BudgetExceededError(
                f"Wall-clock budget exhausted: {elapsed:.3f}s > {self.budget.max_duration_s:.3f}s"
            )
        self.steps_used += 1
        self.tokens_used += tokens


def test_token_and_step_budget_enforcement() -> None:
    enforcer = BudgetEnforcer(
        ResourceBudget(max_tokens=100, max_steps=3, max_duration_s=5.0, max_payload_bytes=1024)
    )
    enforcer.record_step(40, b"ok")
    enforcer.record_step(40, b"ok")
    assert enforcer.tokens_used == 80
    assert enforcer.steps_used == 2

    # Exceeding token budget raises BudgetExceededError without mutating counters
    try:
        enforcer.record_step(30, b"too-many-tokens")
        raise AssertionError("Expected BudgetExceededError for token exhaustion")
    except BudgetExceededError as exc:
        assert "Token budget exhausted" in str(exc)
    assert enforcer.tokens_used == 80

    # 3rd step within token budget succeeds, 4th step exceeds max_steps
    enforcer.record_step(20, b"ok")
    try:
        enforcer.record_step(0, b"extra-step")
        raise AssertionError("Expected BudgetExceededError for step exhaustion")
    except BudgetExceededError as exc:
        assert "Step budget exhausted" in str(exc)


def test_payload_and_wall_clock_exhaustion() -> None:
    enforcer = BudgetEnforcer(
        ResourceBudget(max_tokens=1000, max_steps=10, max_duration_s=0.05, max_payload_bytes=16)
    )
    try:
        enforcer.record_step(1, b"x" * 32)
        raise AssertionError("Expected BudgetExceededError for payload exhaustion")
    except BudgetExceededError as exc:
        assert "Payload size" in str(exc)

    time.sleep(0.06)
    try:
        enforcer.record_step(1, b"ok")
        raise AssertionError("Expected BudgetExceededError for wall-clock exhaustion")
    except BudgetExceededError as exc:
        assert "Wall-clock budget exhausted" in str(exc)


if __name__ == "__main__":
    test_token_and_step_budget_enforcement()
    test_payload_and_wall_clock_exhaustion()
    print("APEX-164 PASS: resource exhaustion & budget enforcement QA passed.")
