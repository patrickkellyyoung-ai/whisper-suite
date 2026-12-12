"""Interactive vs background priority lanes (ATLAS-235).

Interactive chat requests are served before queued background jobs.
A background job already in the decode slot finishes its current step,
then the interactive request is admitted next. That keeps interactive
time-to-first-token at one step under a loaded background queue.
"""
from __future__ import annotations

import sys
from collections import deque
from typing import Optional, Sequence

INTERACTIVE = "interactive"
BACKGROUND = "background"


class PriorityError(ValueError):
    pass


class Request:
    def __init__(self, request_id: str, lane: str, tokens: int = 1) -> None:
        if not request_id or not str(request_id).strip():
            raise PriorityError("request_id is required")
        if lane not in (INTERACTIVE, BACKGROUND):
            raise PriorityError(f"unknown lane {lane!r}")
        if tokens < 1:
            raise PriorityError("tokens must be >= 1")
        self.request_id = str(request_id).strip()
        self.lane = lane
        self.tokens_left = int(tokens)
        self.enqueued_at: Optional[int] = None
        self.first_token_at: Optional[int] = None

    @property
    def ttft_steps(self) -> Optional[int]:
        if self.enqueued_at is None or self.first_token_at is None:
            return None
        return self.first_token_at - self.enqueued_at


class PriorityScheduler:
    def __init__(self) -> None:
        self._interactive: deque[Request] = deque()
        self._background: deque[Request] = deque()
        self._active: Optional[Request] = None
        self.step = 0
        self._seen: set[str] = set()

    def submit(self, request_id: str, lane: str, tokens: int = 1) -> Request:
        if request_id in self._seen:
            raise PriorityError(f"duplicate request {request_id}")
        req = Request(request_id, lane, tokens)
        req.enqueued_at = self.step
        self._seen.add(req.request_id)
        if lane == INTERACTIVE:
            self._interactive.append(req)
        else:
            self._background.append(req)
        return req

    def _promote(self) -> Optional[Request]:
        if self._interactive:
            return self._interactive.popleft()
        if self._background:
            return self._background.popleft()
        return None

    def tick(self) -> Optional[str]:
        """Advance one decode step. Interactive work is chosen before background."""
        if self._active is None or self._active.tokens_left <= 0:
            self._active = self._promote()
        elif self._interactive and self._active.lane == BACKGROUND:
            # Preempt between steps: park the background job and serve chat.
            self._background.appendleft(self._active)
            self._active = self._interactive.popleft()
        if self._active is None:
            return None
        if self._active.first_token_at is None:
            self._active.first_token_at = self.step
        self._active.tokens_left -= 1
        served = self._active.request_id
        self.step += 1
        if self._active.tokens_left <= 0:
            self._active = None
        return served


def _self_test() -> None:
    sched = PriorityScheduler()
    background = [sched.submit(f"bg{i}", BACKGROUND, tokens=4) for i in range(6)]
    # One background step is in flight, then chat arrives.
    first = sched.tick()
    assert first == "bg0"
    chat = sched.submit("chat", INTERACTIVE, tokens=1)
    order = [sched.tick() for _ in range(3)]
    assert order[0] == "chat"
    assert chat.ttft_steps == 0
    # The parked background job resumes and no chat waits behind the whole queue.
    assert background[0].ttft_steps == 0
    assert chat.ttft_steps < 6
    # Fresh scheduler: interactive submitted after a full background queue
    # still starts before any background request.
    fresh = PriorityScheduler()
    queued = [fresh.submit(f"q{i}", BACKGROUND, tokens=2) for i in range(8)]
    live = fresh.submit("live", INTERACTIVE, tokens=1)
    served = []
    for _ in range(20):
        item = fresh.tick()
        if item is None:
            break
        served.append(item)
    assert served[0] == "live"
    assert live.ttft_steps == 0
    assert all((r.ttft_steps or 0) > live.ttft_steps for r in queued)
    try:
        fresh.submit("live", INTERACTIVE)
        raise AssertionError("duplicate must fail")
    except PriorityError:
        pass
    try:
        PriorityScheduler().submit("x", "batch")
        raise AssertionError("bad lane must fail")
    except PriorityError:
        pass
    print("ATLAS_235_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("priority.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
