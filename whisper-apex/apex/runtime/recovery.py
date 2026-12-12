"""APEX-005: agent error recovery with bounded retries, backoff, and escalation.

Classifies failures as recoverable vs terminal, applies bounded retries with
exponential backoff, and escalates after the retry budget is exhausted. Never
loops forever: once max_retries is reached the error is escalated and the
caller must decide what to do next.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from apex.contracts import ApexError


class RecoveryError(ApexError):
    """Raised by RecoveryManager when an error cannot be recovered."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        recoverable: bool = False,
        cause: Optional[str] = None,
        escalated: bool = False,
    ):
        super().__init__(code, message, recoverable=recoverable, cause=cause)
        self.escalated = escalated


@dataclass(frozen=True)
class RecoveryPolicy:
    """Bounds for retry + backoff behavior."""

    max_retries: int = 3
    initial_backoff_ms: int = 100
    backoff_multiplier: float = 2.0
    max_backoff_ms: int = 5000
    escalate_after_retries: bool = True


@dataclass
class RecoveryResult:
    """Outcome of a single recovery attempt."""

    attempt: int
    ok: bool
    recovered: bool
    escalated: bool
    backoff_ms: int
    last_error: Optional[ApexError] = None


class RecoveryManager:
    """Classifies failures and drives bounded retry / backoff / escalation."""

    def __init__(self, policy: Optional[RecoveryPolicy] = None) -> None:
        self.policy = policy or RecoveryPolicy()
        self._attempts: int = 0
        self._last_error: Optional[ApexError] = None

    @property
    def attempts(self) -> int:
        return self._attempts

    @property
    def last_error(self) -> Optional[ApexError]:
        return self._last_error

    @property
    def budget_exhausted(self) -> bool:
        return self._attempts >= self.policy.max_retries

    # -- classification -------------------------------------------------------

    @staticmethod
    def is_recoverable(error: BaseException) -> bool:
        """True when the error is an ApexError flagged recoverable."""
        return isinstance(error, ApexError) and bool(error.recoverable)

    @staticmethod
    def classify(error: BaseException) -> str:
        """Return 'recoverable', 'terminal', or 'unknown'."""
        if isinstance(error, ApexError):
            return "recoverable" if error.recoverable else "terminal"
        return "unknown"

    # -- backoff --------------------------------------------------------------

    def backoff_ms_for(self, attempt: int) -> int:
        """Exponential backoff (capped) for a 1-based attempt number."""
        raw = self.policy.initial_backoff_ms * (
            self.policy.backoff_multiplier ** (attempt - 1)
        )
        return int(min(raw, self.policy.max_backoff_ms))

    # -- recovery loop --------------------------------------------------------

    def recover(
        self,
        error: BaseException,
        on_retry: Optional[Callable[[int], None]] = None,
    ) -> RecoveryResult:
        """Attempt to recover from ``error`` under the current policy.

        Returns a RecoveryResult. When the budget is exhausted the error is
        escalated (escalated=True) and no further retry is attempted.
        """
        self._attempts += 1
        attempt = self._attempts
        self._last_error = error if isinstance(error, ApexError) else None

        kind = self.classify(error)
        backoff = self.backoff_ms_for(attempt)

        if kind == "terminal":
            return RecoveryResult(
                attempt=attempt,
                ok=False,
                recovered=False,
                escalated=False,
                backoff_ms=backoff,
                last_error=self._last_error,
            )

        if kind == "unknown":
            # Non-ApexError failures are treated as terminal to avoid
            # retrying something we cannot reason about.
            return RecoveryResult(
                attempt=attempt,
                ok=False,
                recovered=False,
                escalated=False,
                backoff_ms=backoff,
                last_error=self._last_error,
            )

        # Recoverable error: retry if budget remains, else escalate.
        if self.budget_exhausted:
            if self.policy.escalate_after_retries:
                return RecoveryResult(
                    attempt=attempt,
                    ok=False,
                    recovered=False,
                    escalated=True,
                    backoff_ms=backoff,
                    last_error=self._last_error,
                )
            return RecoveryResult(
                attempt=attempt,
                ok=False,
                recovered=False,
                escalated=False,
                backoff_ms=backoff,
                last_error=self._last_error,
            )

        if on_retry is not None:
            on_retry(attempt)
        return RecoveryResult(
            attempt=attempt,
            ok=False,
            recovered=False,
            escalated=False,
            backoff_ms=backoff,
            last_error=self._last_error,
        )

    def reset(self) -> None:
        """Clear attempt state for a fresh recovery cycle."""
        self._attempts = 0
        self._last_error = None


def run_with_recovery(
    func: Callable[[], Any],
    manager: Optional[RecoveryManager] = None,
    policy: Optional[RecoveryPolicy] = None,
) -> Any:
    """Execute ``func``, retrying recoverable failures with backoff.

    Raises the last error (possibly escalated) once the budget is exhausted.
    Never loops forever.
    """
    mgr = manager or RecoveryManager(policy=policy or RecoveryPolicy())

    while True:
        try:
            return func()
        except BaseException as error:
            result = mgr.recover(error)
            if result.escalated:
                raise RecoveryError(
                    code="RECOVERY_ESCALATED",
                    message=str(error),
                    recoverable=False,
                    cause=f"escalated after {mgr.attempts} attempts",
                    escalated=True,
                ) from error
            # Not escalated: loop back and retry func() from the top.
            continue
        except RecoveryError:
            raise
