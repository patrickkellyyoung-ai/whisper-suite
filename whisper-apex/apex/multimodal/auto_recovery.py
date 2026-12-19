"""Autonomous multi-step recovery & self-heal retry loop (APEX2-103-R2).

A recovery plan is an ordered list of steps. Each step has an action that may
fail. The loop:

  * retries a failed step with exponential backoff, but only for transient
    errors (TimeoutError, ConnectionError, OSError); any other exception is
    permanent and escalates immediately without wasting retries,
  * runs the step's optional ``heal`` callable after each failed attempt
    (for example restarting a server or reloading a model) before retrying,
  * stops the whole plan once a step exhausts its attempts, and reports which
    step failed,
  * enforces a global attempt budget and a wall-time budget so a broken plan
    cannot loop forever.

Sleep and clock are injectable, so the backoff schedule is tested exactly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

TRANSIENT = (TimeoutError, ConnectionError, OSError)


class RecoveryError(Exception):
    """Raised for invalid plans or policies (not for failures inside a plan)."""


@dataclass(frozen=True)
class Step:
    name: str
    action: Callable[[], object]
    heal: Optional[Callable[[Exception], None]] = None
    max_attempts: int = 3


@dataclass(frozen=True)
class Policy:
    base_backoff_s: float = 0.5
    max_backoff_s: float = 8.0
    total_attempt_budget: int = 20
    wall_budget_s: float = 300.0


@dataclass
class AttemptLog:
    step: str
    attempt: int
    outcome: str         # ok | transient | permanent | budget
    detail: str = ""
    backoff_s: float = 0.0


@dataclass
class RecoveryReport:
    success: bool
    results: dict = field(default_factory=dict)
    failed_step: Optional[str] = None
    log: List[AttemptLog] = field(default_factory=list)

    @property
    def attempts_used(self) -> int:
        return len(self.log)


def backoff_for(attempt: int, policy: Policy) -> float:
    """Delay before retry number ``attempt`` (1-based): base * 2**(attempt-1), capped."""
    return min(policy.max_backoff_s, policy.base_backoff_s * (2 ** (attempt - 1)))


def run_plan(
    steps: Sequence[Step],
    policy: Optional[Policy] = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> RecoveryReport:
    policy = policy or Policy()
    if not steps:
        raise RecoveryError("plan has no steps")
    names = [s.name for s in steps]
    if len(set(names)) != len(names):
        raise RecoveryError("step names must be unique")
    for s in steps:
        if s.max_attempts < 1:
            raise RecoveryError(f"step {s.name!r} needs at least one attempt")

    report = RecoveryReport(success=False)
    started = clock()
    total = 0
    for step in steps:
        for attempt in range(1, step.max_attempts + 1):
            if total >= policy.total_attempt_budget or clock() - started > policy.wall_budget_s:
                report.log.append(AttemptLog(step.name, attempt, "budget", "global budget exhausted"))
                report.failed_step = step.name
                return report
            total += 1
            try:
                value = step.action()
            except Exception as exc:  # noqa: BLE001 - classified below
                transient = isinstance(exc, TRANSIENT)
                if not transient:
                    report.log.append(AttemptLog(step.name, attempt, "permanent",
                                                 f"{type(exc).__name__}: {exc}"))
                    report.failed_step = step.name
                    return report
                last_attempt = attempt == step.max_attempts
                wait = 0.0 if last_attempt else backoff_for(attempt, policy)
                report.log.append(AttemptLog(step.name, attempt, "transient",
                                             f"{type(exc).__name__}: {exc}", wait))
                if last_attempt:
                    break
                if step.heal is not None:
                    try:
                        step.heal(exc)
                    except Exception as heal_exc:  # a failed heal is recorded, retry continues
                        report.log.append(AttemptLog(step.name, attempt, "transient",
                                                     f"heal failed: {heal_exc}"))
                sleep(wait)
                continue
            report.log.append(AttemptLog(step.name, attempt, "ok"))
            report.results[step.name] = value
            break
        if step.name not in report.results:
            report.failed_step = step.name
            return report
    report.success = True
    return report


def main() -> int:
    calls = {"n": 0}

    def flaky_fetch():
        calls["n"] += 1
        if calls["n"] < 2:
            raise TimeoutError("slow")
        return "model-ready"

    report = run_plan(
        [Step("fetch", flaky_fetch, max_attempts=3)],
        sleep=lambda s: None,
    )
    assert report.success and report.results["fetch"] == "model-ready"
    assert [a.outcome for a in report.log] == ["transient", "ok"]
    print("auto_recovery self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
