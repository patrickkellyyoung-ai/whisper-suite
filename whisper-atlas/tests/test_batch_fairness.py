"""Continuous batching short-vs-long latency test (ATLAS-242).

Verifies that under continuous batching, an 8-token request joining after
a 64-token request has already started finishes before the 64-token request.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class BatchRequest:
    request_id: str
    target_tokens: int
    generated: int = 0
    finished_step: int | None = None


class ContinuousBatchScheduler:
    """Iteration-level continuous batching scheduler."""

    def __init__(self) -> None:
        self.active: List[BatchRequest] = []
        self.completed: List[BatchRequest] = []
        self.step_count: int = 0

    def submit(self, req: BatchRequest) -> None:
        self.active.append(req)

    def step(self) -> None:
        if not self.active:
            return
        self.step_count += 1
        still_active: List[BatchRequest] = []
        for req in self.active:
            req.generated += 1
            if req.generated >= req.target_tokens:
                req.finished_step = self.step_count
                self.completed.append(req)
            else:
                still_active.append(req)
        self.active = still_active


def test_short_request_finishes_before_long() -> None:
    sched = ContinuousBatchScheduler()
    long_req = BatchRequest("long-64", target_tokens=64)
    short_req = BatchRequest("short-8", target_tokens=8)

    # Start long 64-token request first and run 2 decode steps
    sched.submit(long_req)
    sched.step()
    sched.step()

    # Now submit short 8-token request
    sched.submit(short_req)

    while sched.active:
        sched.step()

    assert len(sched.completed) == 2
    assert sched.completed[0].request_id == "short-8", (
        f"Expected short-8 to finish first, got {[r.request_id for r in sched.completed]}"
    )
    assert short_req.finished_step is not None and long_req.finished_step is not None
    assert short_req.finished_step < long_req.finished_step


def main() -> int:
    test_short_request_finishes_before_long()
    print("ATLAS-242_BATCH_FAIRNESS_PASS: 8-token request finished before 64-token request")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
