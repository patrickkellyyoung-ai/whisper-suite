"""WHISP-448: std.retry_queue — dead-letter queue for resilient pipelines.

``RetryQueue`` holds payloads until a handler succeeds: failures
reschedule with exponential backoff (``base_delay * 2**attempts``,
capped, optional jitter hook) and, once ``max_attempts`` is exhausted,
the envelope moves to the dead-letter list with its full failure
history for inspection or ``replay``. The clock is injectable so
pipelines (and tests) control time explicitly; ordering is by
``not_before`` then submission sequence.
"""
from __future__ import annotations

import time
import uuid

from dataclasses import dataclass, field


class DlqError(ValueError):
    pass


@dataclass
class Envelope:
    id: str
    payload: object
    attempts: int = 0
    max_attempts: int = 3
    not_before: float = 0.0
    created: float = 0.0
    last_error: str | None = None
    history: list = field(default_factory=list)  # [(ts, error_str), ...]

    @property
    def exhausted(self) -> bool:
        return self.attempts >= self.max_attempts


@dataclass(frozen=True)
class ProcessStats:
    processed: int
    succeeded: int
    retried: int
    dead: int


class RetryQueue:
    def __init__(self, *, base_delay: float = 1.0, max_delay: float = 60.0,
                 clock=None, jitter=None):
        if base_delay < 0 or max_delay < 0:
            raise DlqError("delays must be >= 0")
        if base_delay > max_delay and max_delay > 0:
            raise DlqError("base_delay must be <= max_delay")
        self._clock = clock or time.time
        self.base_delay = float(base_delay)
        self.max_delay = float(max_delay)
        self._jitter = jitter
        self._queue: dict[str, Envelope] = {}
        self._dead: dict[str, Envelope] = {}
        self._seq = 0

    # -- submission -------------------------------------------------------------------
    def submit(self, payload, *, max_attempts: int = 3, delay: float = 0.0) -> str:
        if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) \
                or max_attempts < 1:
            raise DlqError(f"max_attempts must be an int >= 1, got {max_attempts!r}")
        if delay < 0:
            raise DlqError(f"delay must be >= 0, got {delay}")
        self._seq += 1
        env = Envelope(
            id=uuid.uuid4().hex,
            payload=payload,
            max_attempts=max_attempts,
            not_before=self._clock() + float(delay),
            created=self._clock(),
        )
        env._seq = self._seq  # ordering tiebreak (not a dataclass field)
        self._queue[env.id] = env
        return env.id

    # -- inspection ---------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._queue)

    def ready(self) -> list[Envelope]:
        now = self._clock()
        ready = [e for e in self._queue.values() if e.not_before <= now]
        ready.sort(key=lambda e: (e.not_before, getattr(e, "_seq", 0)))
        return ready

    def ready_count(self) -> int:
        return len(self.ready())

    def get(self, envelope_id: str) -> Envelope | None:
        return self._queue.get(envelope_id) or self._dead.get(envelope_id)

    def dead_letters(self) -> list[Envelope]:
        return list(self._dead.values())

    def dead_count(self) -> int:
        return len(self._dead)

    # -- outcomes -----------------------------------------------------------------------
    def _delay_for(self, attempts: int) -> float:
        delay = min(self.max_delay, self.base_delay * (2 ** (attempts - 1)))
        return float(self._jitter(delay)) if self._jitter else delay

    def ack(self, envelope_id: str) -> bool:
        return self._queue.pop(envelope_id, None) is not None

    def nack(self, envelope_id: str, error) -> Envelope:
        env = self._queue.get(envelope_id)
        if env is None:
            raise DlqError(f"unknown envelope {envelope_id!r}")
        env.attempts += 1
        env.last_error = f"{type(error).__name__}: {error}" \
            if isinstance(error, BaseException) else str(error)
        env.history.append((self._clock(), env.last_error))
        if env.exhausted:
            del self._queue[env.id]
            self._dead[env.id] = env
        else:
            env.not_before = self._clock() + self._delay_for(env.attempts)
        return env

    def replay(self, envelope_id: str | None = None, *, reset_attempts: bool = True) -> int:
        """Move dead letter(s) back to the live queue; returns count moved."""
        if envelope_id is None:
            targets = list(self._dead.values())
        else:
            env = self._dead.get(envelope_id)
            if env is None:
                raise DlqError(f"no dead letter {envelope_id!r}")
            targets = [env]
        for env in targets:
            self._seq += 1
            env._seq = self._seq
            if reset_attempts:
                env.attempts = 0
                env.last_error = None
            padded_max = env.max_attempts if not reset_attempts else max(env.attempts + 1, env.max_attempts)
            env.max_attempts = padded_max if reset_attempts else env.max_attempts
            env.not_before = self._clock()
            self._queue[env.id] = env
            self._dead.pop(env.id, None)
        return len(targets)

    def purge_dead(self) -> int:
        count = len(self._dead)
        self._dead.clear()
        return count

    # -- processing ---------------------------------------------------------------------
    def process(self, handler, *, limit: int | None = None) -> ProcessStats:
        """Run ``handler(payload)`` over ready envelopes once.

        Success acks; exceptions nack (retry with backoff or dead-letter).
        Returns exact per-outcome counts.
        """
        if not callable(handler):
            raise DlqError(f"handler must be callable, got {type(handler).__name__}")
        batch = self.ready()
        if limit is not None:
            batch = batch[:max(0, int(limit))]
        succeeded = retried = dead = 0
        for env in batch:
            try:
                handler(env.payload)
            except Exception as exc:  # noqa: BLE001 - handler failure is the queue's job
                was_dead = env.id in self._queue
                self.nack(env.id, exc)
                if env.id in self._dead and was_dead:
                    dead += 1
                else:
                    retried += 1
            else:
                self.ack(env.id)
                succeeded += 1
        return ProcessStats(processed=len(batch), succeeded=succeeded,
                            retried=retried, dead=dead)


__all__ = ["DlqError", "Envelope", "ProcessStats", "RetryQueue"]
