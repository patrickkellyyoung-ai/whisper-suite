"""Token-boundary priority lanes for interactive ATLAS and swarm generation.

Interactive requests take the next decode slot, while a configurable burst cap
guarantees that queued background swarm work also receives service. Jobs rotate
at every token, so a long generation cannot monopolize a lane. The scheduler is
thread-safe and supports bounded waits, cancellation, shutdown, and live metrics.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Deque, Optional

INTERACTIVE = "interactive"
FOREGROUND = "foreground"
BACKGROUND = "background"
LANES = (INTERACTIVE, FOREGROUND, BACKGROUND)


class SchedulerError(ValueError):
    """Invalid job or scheduler transition."""


@dataclass
class ScheduledJob:
    request_id: str
    lane: str
    total_tokens: int
    remaining_tokens: int
    submitted_step: int
    submitted_at: float = field(default_factory=time.monotonic)
    first_token_step: Optional[int] = None
    completed_step: Optional[int] = None
    cancelled: bool = False

    @property
    def emitted_tokens(self) -> int:
        return self.total_tokens - self.remaining_tokens

    @property
    def first_token_wait(self) -> Optional[int]:
        if self.first_token_step is None:
            return None
        return self.first_token_step - self.submitted_step

    @property
    def done(self) -> bool:
        return self.remaining_tokens == 0 or self.cancelled


class PriorityLaneScheduler:
    """Fair token scheduler with interactive preference and bounded background delay.

    Consecutive interactive tokens are capped by ``interactive_burst`` whenever
    lower-priority work is waiting. Foreground tokens are similarly capped by
    ``foreground_burst`` before background receives a token. FIFO round robin
    within each lane lets each request progress one token at a time.
    """

    def __init__(self, *, interactive_burst: int = 8, foreground_burst: int = 4):
        if isinstance(interactive_burst, bool) or not isinstance(interactive_burst, int) or interactive_burst < 1:
            raise SchedulerError("interactive_burst must be a positive integer")
        if isinstance(foreground_burst, bool) or not isinstance(foreground_burst, int) or foreground_burst < 1:
            raise SchedulerError("foreground_burst must be a positive integer")
        self.interactive_burst = interactive_burst
        self.foreground_burst = foreground_burst
        self._queues: dict[str, Deque[ScheduledJob]] = {lane: deque() for lane in LANES}
        self._jobs: dict[str, ScheduledJob] = {}
        self._completed: OrderedDict[str, ScheduledJob] = OrderedDict()
        self._history_limit = 2048
        self._condition = threading.Condition(threading.RLock())
        self._step = 0
        self._interactive_streak = 0
        self._foreground_streak = 0
        self._lower_turn = FOREGROUND
        self._closed = False
        self._served = {lane: 0 for lane in LANES}
        self._cancelled = 0

    @property
    def step(self) -> int:
        with self._condition:
            return self._step

    def submit(self, request_id: str, lane: str, tokens: int) -> ScheduledJob:
        request_id = str(request_id).strip() if request_id is not None else ""
        if not request_id:
            raise SchedulerError("request_id is required")
        if lane == "swarm":
            lane = BACKGROUND
        if lane not in LANES:
            raise SchedulerError(f"lane must be one of {LANES} (or 'swarm')")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
            raise SchedulerError("tokens must be a positive integer")
        with self._condition:
            if self._closed:
                raise SchedulerError("scheduler is shut down")
            if request_id in self._jobs or request_id in self._completed:
                raise SchedulerError(f"duplicate request_id: {request_id}")
            job = ScheduledJob(request_id, lane, tokens, tokens, self._step)
            self._jobs[request_id] = job
            self._queues[lane].append(job)
            self._condition.notify()
            return job

    def _choose_lane(self) -> Optional[str]:
        interactive_waiting = bool(self._queues[INTERACTIVE])
        lower_waiting = bool(self._queues[FOREGROUND] or self._queues[BACKGROUND])
        if interactive_waiting and (not lower_waiting or self._interactive_streak < self.interactive_burst):
            return INTERACTIVE

        fg_waiting = bool(self._queues[FOREGROUND])
        bg_waiting = bool(self._queues[BACKGROUND])
        if fg_waiting and bg_waiting:
            if self._foreground_streak >= self.foreground_burst:
                return BACKGROUND
            return FOREGROUND
        if fg_waiting:
            return FOREGROUND
        if bg_waiting:
            return BACKGROUND
        if interactive_waiting:
            return INTERACTIVE
        return None

    def _remember_completed(self, job: ScheduledJob) -> None:
        self._completed[job.request_id] = job
        self._completed.move_to_end(job.request_id)
        while len(self._completed) > self._history_limit:
            self._completed.popitem(last=False)

    def next_token(self, *, block: bool = False, timeout: Optional[float] = None) -> Optional[ScheduledJob]:
        """Dispatch one token and return its job; return ``None`` if idle/closed.

        A returned job's ``remaining_tokens`` is decremented. The scheduler owns
        its state; the object is provided as the token's correlation record.
        ``timeout`` follows Condition.wait semantics and is measured in seconds.
        """
        if timeout is not None and (not isinstance(timeout, (int, float)) or timeout < 0):
            raise SchedulerError("timeout must be a non-negative number")
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while True:
                lane = self._choose_lane()
                if lane is not None:
                    job = self._queues[lane].popleft()
                    if job.cancelled:
                        continue
                    if job.first_token_step is None:
                        job.first_token_step = self._step
                    job.remaining_tokens -= 1
                    self._served[lane] += 1
                    if lane == INTERACTIVE:
                        self._interactive_streak += 1
                    else:
                        self._interactive_streak = 0
                    if lane == FOREGROUND:
                        self._foreground_streak += 1
                        self._lower_turn = BACKGROUND
                    elif lane == BACKGROUND:
                        self._foreground_streak = 0
                        self._lower_turn = FOREGROUND
                    self._step += 1
                    if job.remaining_tokens == 0:
                        job.completed_step = self._step
                        self._jobs.pop(job.request_id, None)
                        self._remember_completed(job)
                    else:
                        self._queues[lane].append(job)
                    self._condition.notify_all()
                    return job
                if self._closed or not block:
                    return None
                wait_for = None if deadline is None else deadline - time.monotonic()
                if wait_for is not None and wait_for <= 0:
                    return None
                self._condition.wait(wait_for)

    def cancel(self, request_id: str) -> bool:
        """Cancel pending work; already completed or unknown IDs return False."""
        with self._condition:
            job = self._jobs.pop(str(request_id), None)
            if job is None:
                return False
            job.cancelled = True
            job.remaining_tokens = 0
            self._cancelled += 1
            job.completed_step = self._step
            self._remember_completed(job)
            # Stale queue references are lazily skipped by next_token; compact
            # this request's lane now so cancellation immediately frees capacity.
            queue = self._queues[job.lane]
            self._queues[job.lane] = deque(item for item in queue if item.request_id != job.request_id)
            self._condition.notify_all()
            return True

    def get_job(self, request_id: str) -> Optional[ScheduledJob]:
        with self._condition:
            return self._jobs.get(request_id) or self._completed.get(request_id)

    def snapshot(self) -> dict:
        with self._condition:
            return {
                "step": self._step,
                "closed": self._closed,
                "queued_jobs": {lane: len(self._queues[lane]) for lane in LANES},
                "queued_tokens": {lane: sum(job.remaining_tokens for job in self._queues[lane]) for lane in LANES},
                "served_tokens": dict(self._served),
                "cancelled_jobs": self._cancelled,
                "active_request_ids": sorted(self._jobs),
                "interactive_burst": self.interactive_burst,
                "foreground_burst": self.foreground_burst,
            }

    def shutdown(self, *, cancel_pending: bool = False) -> None:
        with self._condition:
            self._closed = True
            if cancel_pending:
                for job in list(self._jobs.values()):
                    job.cancelled = True
                    job.remaining_tokens = 0
                    self._cancelled += 1
                    job.completed_step = self._step
                    self._remember_completed(job)
                self._jobs.clear()
                for queue in self._queues.values():
                    queue.clear()
            self._condition.notify_all()


def _self_test() -> None:
    scheduler = PriorityLaneScheduler(interactive_burst=3, foreground_burst=2)
    bg = scheduler.submit("swarm-1", "swarm", 20)
    foreground = scheduler.submit("ui-prefetch", FOREGROUND, 4)
    live = scheduler.submit("chat-live", INTERACTIVE, 2)
    order = [scheduler.next_token().request_id for _ in range(12)]
    assert order[:2] == ["chat-live", "chat-live"], order
    assert "swarm-1" in order[:5], order
    assert "ui-prefetch" in order[:8], order
    assert live.first_token_wait == 0
    assert bg.first_token_wait is not None and bg.first_token_wait <= scheduler.interactive_burst + scheduler.foreground_burst
    assert foreground.emitted_tokens > 0

    # Round-robin within a lane prevents a long job from blocking a short one.
    rr = PriorityLaneScheduler()
    long = rr.submit("long", BACKGROUND, 5)
    short = rr.submit("short", BACKGROUND, 1)
    assert rr.next_token().request_id == "long"
    assert rr.next_token().request_id == "short"
    assert short.completed_step == 2
    assert long.emitted_tokens == 1

    # Cancellation removes queued capacity and duplicate IDs are rejected.
    assert rr.cancel("long")
    assert not rr.cancel("long")
    try:
        rr.submit("short", INTERACTIVE, 1)
    except SchedulerError:
        pass
    else:
        raise AssertionError("completed request IDs cannot be reused")
    for request_id, lane, tokens in (("", BACKGROUND, 1), ("bad", "unknown", 1), ("bad2", BACKGROUND, 0)):
        try:
            rr.submit(request_id, lane, tokens)
        except SchedulerError:
            pass
        else:
            raise AssertionError("invalid request was accepted")

    # A waiting consumer wakes on submit, and shutdown wakes/terminates waiters.
    waiter = PriorityLaneScheduler()
    output: list[str] = []
    consumer = threading.Thread(target=lambda: output.append(waiter.next_token(block=True, timeout=2).request_id))
    consumer.start()
    time.sleep(0.02)
    waiter.submit("wake", INTERACTIVE, 1)
    consumer.join(timeout=2)
    assert not consumer.is_alive() and output == ["wake"]
    waiter.shutdown()
    assert waiter.next_token() is None
    try:
        waiter.submit("closed", INTERACTIVE, 1)
    except SchedulerError:
        pass
    else:
        raise AssertionError("shutdown scheduler accepted a job")

    metrics = scheduler.snapshot()
    assert metrics["step"] == 12
    assert sum(metrics["served_tokens"].values()) == 12
    assert metrics["served_tokens"][INTERACTIVE] == 2
    assert metrics["cancelled_jobs"] == 0
    print(f"ATLAS3_129_R2_OK steps={metrics['step']} interactive={metrics['served_tokens'][INTERACTIVE]} "
          f"foreground={metrics['served_tokens'][FOREGROUND]} background={metrics['served_tokens'][BACKGROUND]}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", action="store_true", help="print an empty scheduler's initial metrics")
    args = parser.parse_args(argv)
    if args.snapshot:
        scheduler = PriorityLaneScheduler()
        print(json.dumps(scheduler.snapshot(), indent=2, sort_keys=True))
    else:
        _self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
