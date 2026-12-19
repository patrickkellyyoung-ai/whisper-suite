"""Chunked prefill scheduler (ATLAS3-063).

Pillar 2 of Whisper ATLAS v3.0 Zero-Wrapper: GPU-resident transformer forward.

A long prompt prefilled in one GPU dispatch can trip Windows' TDR watchdog
(2 s default) and reset the device. This scheduler splits each prompt into
contiguous chunks of at most ``chunk_size`` tokens (512 by default), and runs
one tick of work at a time:

  * Requests are ordered by descending priority, then FIFO arrival order.
  * Each tick gives every active request at most one chunk so a long prompt
    cannot starve short ones.
  * The total tokens dispatched per tick is capped by ``max_batch_tokens``;
    a chunk that would exceed the remaining budget is shortened, and the rest
    of the prompt continues on the next tick.
  * Every chunk carries its absolute KV start position so the caller writes
    the newly computed KV entries at the right place.

Pure-Python state machine; no GPU calls. A passing self-test prints
ATLAS3_063_OK.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PASS_TOKEN = "ATLAS3_063_OK"
DEFAULT_CHUNK_SIZE = 512
HARD_CHUNK_LIMIT = 4096

STATE_PENDING = "pending"
STATE_RUNNING = "running"
STATE_DONE = "done"
STATE_CANCELLED = "cancelled"


class ChunkSchedulerError(ValueError):
    """Raised for invalid scheduler configuration or request operations."""


@dataclass(frozen=True)
class ChunkConfig:
    chunk_size: int = DEFAULT_CHUNK_SIZE
    max_batch_tokens: int = 2048
    max_chunks_per_tick: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.chunk_size, int) or self.chunk_size <= 0:
            raise ChunkSchedulerError(
                f"chunk_size must be a positive int, got {self.chunk_size!r}")
        if self.chunk_size > HARD_CHUNK_LIMIT:
            raise ChunkSchedulerError(
                f"chunk_size {self.chunk_size} exceeds TDR-safe hard limit {HARD_CHUNK_LIMIT}")
        if not isinstance(self.max_batch_tokens, int) or self.max_batch_tokens <= 0:
            raise ChunkSchedulerError(
                f"max_batch_tokens must be a positive int, got {self.max_batch_tokens!r}")
        if self.max_chunks_per_tick is not None and (
                not isinstance(self.max_chunks_per_tick, int) or self.max_chunks_per_tick <= 0):
            raise ChunkSchedulerError("max_chunks_per_tick must be a positive int or None")


@dataclass
class PrefillRequest:
    request_id: str
    tokens: Tuple[Any, ...]
    priority: int = 0
    arrival_seq: int = 0
    processed: int = 0
    state: str = STATE_PENDING
    last_served_tick: int = 0

    @property
    def prompt_len(self) -> int:
        return len(self.tokens)

    @property
    def remaining(self) -> int:
        return self.prompt_len - self.processed

    @property
    def is_done(self) -> bool:
        return self.state == STATE_DONE

    @property
    def is_active(self) -> bool:
        return self.state in (STATE_PENDING, STATE_RUNNING)

    def progress(self) -> float:
        if self.prompt_len == 0:
            return 1.0
        return self.processed / self.prompt_len


@dataclass(frozen=True)
class ChunkPlan:
    request_id: str
    start: int
    end: int
    kv_start: int
    tick: int
    is_last: bool
    priority: int = 0

    @property
    def n_tokens(self) -> int:
        return self.end - self.start

    def tokens_of(self, request: PrefillRequest) -> Tuple[Any, ...]:
        return request.tokens[self.start:self.end]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "start": self.start,
            "end": self.end,
            "n_tokens": self.n_tokens,
            "kv_start": self.kv_start,
            "tick": self.tick,
            "is_last": self.is_last,
        }


def chunk_sequence(tokens: Sequence[Any], chunk_size: int = DEFAULT_CHUNK_SIZE
                   ) -> List[Tuple[Any, ...]]:
    """Split a token sequence into consecutive chunks of at most ``chunk_size``."""
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ChunkSchedulerError("chunk_size must be positive")
    seq = tuple(tokens)
    return [seq[i:i + chunk_size] for i in range(0, len(seq), chunk_size)]


class PrefillScheduler:
    """Continuous-batching chunked prefill scheduler."""

    def __init__(self, config: Optional[ChunkConfig] = None):
        self.config = config or ChunkConfig()
        self._requests: Dict[str, PrefillRequest] = {}
        self._arrival = 0
        self._tick = 0
        self.batches: List[List[ChunkPlan]] = []

    # -- request lifecycle -------------------------------------------------
    def submit(self, request_id: str, tokens: Sequence[Any], *,
               priority: int = 0) -> PrefillRequest:
        if not isinstance(request_id, str) or not request_id:
            raise ChunkSchedulerError("request_id must be a non-empty string")
        if request_id in self._requests:
            raise ChunkSchedulerError(f"duplicate request_id {request_id!r}")
        if tokens is None:
            raise ChunkSchedulerError("tokens must not be None")
        if isinstance(tokens, int):
            if tokens <= 0:
                raise ChunkSchedulerError("token count must be positive")
            seq: Tuple[Any, ...] = tuple(range(tokens))
        else:
            seq = tuple(tokens)
        if not seq:
            raise ChunkSchedulerError("request tokens must not be empty")
        if not isinstance(priority, int):
            raise ChunkSchedulerError("priority must be an int")
        self._arrival += 1
        req = PrefillRequest(request_id=request_id, tokens=seq, priority=priority,
                             arrival_seq=self._arrival)
        self._requests[request_id] = req
        return req

    def get(self, request_id: str) -> PrefillRequest:
        try:
            return self._requests[request_id]
        except KeyError:
            raise ChunkSchedulerError(f"unknown request_id {request_id!r}") from None

    def cancel(self, request_id: str) -> None:
        req = self.get(request_id)
        if req.state == STATE_DONE:
            raise ChunkSchedulerError(f"request {request_id!r} already finished")
        req.state = STATE_CANCELLED

    def active_requests(self) -> List[PrefillRequest]:
        return [r for r in self._requests.values() if r.is_active]

    def done_requests(self) -> List[PrefillRequest]:
        return [r for r in self._requests.values() if r.state == STATE_DONE]

    def is_empty(self) -> bool:
        return not self.active_requests()

    def remaining_tokens(self) -> int:
        return sum(r.remaining for r in self.active_requests())

    # -- scheduling --------------------------------------------------------
    def _ordered_active(self) -> List[PrefillRequest]:
        # Priority first, then least-recently-served (round-robin fairness),
        # then FIFO for requests that have waited equally long.
        return sorted(self.active_requests(),
                      key=lambda r: (-r.priority, r.last_served_tick, r.arrival_seq))

    def next_batch(self) -> List[ChunkPlan]:
        """Schedule the next tick's chunks; empty list when nothing is active."""
        self._tick += 1
        budget = self.config.max_batch_tokens
        chunk_limit = self.config.max_chunks_per_tick
        plans: List[ChunkPlan] = []
        ordered = self._ordered_active()
        for req in ordered:
            if budget <= 0:
                break
            if chunk_limit is not None and len(plans) >= chunk_limit:
                break
            if not req.is_active:
                continue
            take = min(self.config.chunk_size, req.remaining, budget)
            if take <= 0:
                continue
            start = req.processed
            end = start + take
            req.state = STATE_RUNNING
            req.last_served_tick = self._tick
            req.processed = end
            is_last = req.processed >= req.prompt_len
            if is_last:
                req.state = STATE_DONE
            plans.append(ChunkPlan(
                request_id=req.request_id,
                start=start,
                end=end,
                kv_start=start,
                tick=self._tick,
                is_last=is_last,
                priority=req.priority,
            ))
            budget -= take
        if plans:
            self.batches.append(plans)
        return plans

    def run_all(self, max_ticks: int = 1_000_000) -> List[List[ChunkPlan]]:
        """Run ticks until every active request is done; returns all new batches."""
        started = len(self.batches)
        ticks = 0
        while not self.is_empty():
            if ticks >= max_ticks:
                raise ChunkSchedulerError(
                    f"scheduler did not finish within {max_ticks} ticks")
            if not self.next_batch():
                raise ChunkSchedulerError("scheduler made no progress")
            ticks += 1
        return self.batches[started:]

    def estimated_ticks(self) -> int:
        """Lower bound on remaining ticks given chunk/max-batch limits."""
        active = self.active_requests()
        if not active:
            return 0
        per_tick_chunks = self.config.max_batch_tokens // self.config.chunk_size
        total_work_chunks = sum(
            (r.remaining + self.config.chunk_size - 1) // self.config.chunk_size
            for r in active)
        if self.config.max_chunks_per_tick is not None:
            per_tick_chunks = min(per_tick_chunks, self.config.max_chunks_per_tick)
        per_tick_chunks = max(1, per_tick_chunks)
        return max(
            max((r.remaining + self.config.chunk_size - 1) // self.config.chunk_size
                for r in active),
            (total_work_chunks + per_tick_chunks - 1) // per_tick_chunks,
        )

    def stats(self) -> Dict[str, Any]:
        return {
            "tick": self._tick,
            "total_requests": len(self._requests),
            "active": len(self.active_requests()),
            "done": len(self.done_requests()),
            "remaining_tokens": self.remaining_tokens(),
            "batches_recorded": len(self.batches),
            "chunk_size": self.config.chunk_size,
        }


def main() -> int:
    """Run the ATLAS3-063 test suite and print the pass token on success."""
    import subprocess
    from pathlib import Path

    suite = Path(__file__).resolve().parent / "test_chunked_prefill.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    sched = PrefillScheduler()
    sched.submit("demo", list(range(1100)))
    batches = sched.run_all()
    assert [sum(p.n_tokens for p in b) for b in batches] == [512, 512, 76]
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
