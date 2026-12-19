"""WHISP-393: AI helper rate/budget config & opt-out flag (`--no-ai`)."""

from __future__ import annotations

from dataclasses import dataclass


class AiBudgetExceededError(RuntimeError):
    """Raised when AI helper calls exceed configured budget or --no-ai is set."""


@dataclass
class AiPolicy:
    no_ai: bool = False
    max_calls: int = 20
    calls_used: int = 0

    def check_and_consume(self) -> None:
        if self.no_ai:
            raise AiBudgetExceededError("AI helpers disabled via --no-ai")
        if self.calls_used >= self.max_calls:
            raise AiBudgetExceededError(f"AI call budget exceeded ({self.max_calls})")
        self.calls_used += 1
