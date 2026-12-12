"""Dynamic continuous-batching iteration loop."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ActiveRequest:
    """Request tracked by the continuous-batching loop."""

    req_id: str
    remaining_tokens: int
    generated: list[int] = field(default_factory=list)


class ContinuousBatchLoop:
    """Insert newly arrived requests and retire finished sequences every decode step."""

    def __init__(self) -> None:
        self.pending: list[ActiveRequest] = []
        self.active: list[ActiveRequest] = []
        self.finished_order: list[str] = []

    def submit(self, req_id: str, max_tokens: int) -> None:
        self.pending.append(ActiveRequest(req_id=req_id, remaining_tokens=max_tokens))

    def step(self) -> list[str]:
        """Admit pending requests, decode 1 token each, and retire finished sequences."""
        while self.pending:
            self.active.append(self.pending.pop(0))

        retired: list[str] = []
        still_active: list[ActiveRequest] = []
        for req in self.active:
            req.generated.append(len(req.generated) + 1)
            req.remaining_tokens -= 1
            if req.remaining_tokens <= 0:
                retired.append(req.req_id)
                self.finished_order.append(req.req_id)
            else:
                still_active.append(req)
        self.active = still_active
        return retired

    def cancel(self, req_id: str) -> bool:
        """Cancel a pending or active request mid-batch without disturbing siblings."""
        before = len(self.pending) + len(self.active)
        self.pending = [r for r in self.pending if r.req_id != req_id]
        self.active = [r for r in self.active if r.req_id != req_id]
        return (len(self.pending) + len(self.active)) < before

    def run_until_empty(self) -> list[str]:
        while self.pending or self.active:
            self.step()
        return list(self.finished_order)


def main() -> int:
    loop = ContinuousBatchLoop()
    loop.submit("long_req", 10)
    loop.submit("short_req", 2)
    order = loop.run_until_empty()
    assert order == ["short_req", "long_req"]

    loop2 = ContinuousBatchLoop()
    loop2.submit("keep_a", 3)
    loop2.submit("drop_b", 3)
    loop2.step()
    assert loop2.cancel("drop_b") is True
    order2 = loop2.run_until_empty()
    assert order2 == ["keep_a"]
    print("CONTINUOUS_BATCH_CANCEL_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
