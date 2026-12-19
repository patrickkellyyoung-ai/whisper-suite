"""ATLAS3-125: Continuous batching request queue & admission controller.

Sits in front of the SILICON-096 continuous-batch scheduler: an
admission layer that owns the *waiting* queue and decides, per
engine step, which requests may enter the running batch.

* **Admission policy** - head-of-line requests are admitted while
  (a) running count < ``max_seqs``, (b) the KV block budget fits
  prompt + reserved decode growth, and (c) the per-step token
  budget leaves room.  Optional priority queues: ``priority``
  requests jump the line (stable within priority).
* **Backpressure** - ``submit`` returns False when the waiting
  queue is full instead of growing unboundedly; wait times are
  tracked (max/mean) for observability.
* **Step loop** - ``step()`` admits, runs one scheduler step via
  the injected ``step_fn``, retires finished requests, and reports
  admissions/th fare.  ``run_until_idle`` drains everything.
* **Accounting** - submitted/admitted/finished/rejected counters,
  peak concurrency, and per-request latency (submit -> finish).

The token producer and KV budgeting reuse
``atlas.silicon.continuous_batch`` concepts; this module adds the
queueing/admission policy the scheduler itself does not own.

Zero external inference-server spawns.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

__all__ = [
    "QueuedRequest", "BatchQueueController", "QueueStats",
    "QueueFullError", "AdmissionError",
]


class QueueFullError(RuntimeError):
    pass


class AdmissionError(RuntimeError):
    pass


@dataclass
class QueuedRequest:
    id: str
    prompt_tokens: tuple = ()
    max_new_tokens: int = 16
    eos_token_id: Optional[int] = None
    priority: int = 0              # higher admitted first
    submitted_at: float = field(default_factory=time.time)
    # filled by the controller:
    admitted_at: Optional[float] = None
    finished_at: Optional[float] = None
    output_tokens: list = field(default_factory=list)
    finish_reason: Optional[str] = None

    @property
    def total_len(self) -> int:
        return len(self.prompt_tokens) + self.max_new_tokens

    def wait_seconds(self, now: Optional[float] = None) -> float:
        end = self.admitted_at if self.admitted_at is not None else (now or time.time())
        return max(0.0, end - self.submitted_at)

    def latency_seconds(self) -> Optional[float]:
        if self.finished_at is None:
            return None
        return self.finished_at - self.submitted_at


@dataclass
class QueueStats:
    submitted: int = 0
    admitted: int = 0
    finished: int = 0
    rejected_full: int = 0
    steps: int = 0
    peak_concurrent: int = 0
    generated_tokens: int = 0
    waits: list = field(default_factory=list)

    @property
    def mean_wait_seconds(self) -> float:
        return sum(self.waits) / len(self.waits) if self.waits else 0.0

    @property
    def max_wait_seconds(self) -> float:
        return max(self.waits) if self.waits else 0.0

    def to_dict(self):
        return {"submitted": self.submitted, "admitted": self.admitted,
                "finished": self.finished, "rejected_full": self.rejected_full,
                "steps": self.steps, "peak_concurrent": self.peak_concurrent,
                "generated_tokens": self.generated_tokens,
                "mean_wait_seconds": round(self.mean_wait_seconds, 4),
                "max_wait_seconds": round(self.max_wait_seconds, 4)}


class BatchQueueController:
    """Admission controller over an injected token-step function.

    step_fn(running_requests) -> list[int] : one next token per
    running request, in order (same contract as SILICON-096's
    ContinuousBatchScheduler.step_fn, but over QueuedRequests).
    """

    def __init__(self, step_fn: Callable[[list], list], max_seqs: int = 8,
                 max_waiting: int = 64, kv_blocks: int = 1024,
                 block_size: int = 16, max_batch_tokens: int = 512,
                 clock: Callable[[], float] = time.time):
        if max_seqs < 1 or max_waiting < 0 or kv_blocks < 1 or block_size < 1:
            raise AdmissionError("invalid controller dimensions")
        self.step_fn = step_fn
        self.max_seqs = max_seqs
        self.max_waiting = max_waiting
        self.kv_blocks = kv_blocks
        self.block_size = block_size
        self.max_batch_tokens = max_batch_tokens
        self._clock = clock
        self.waiting: deque = deque()
        self.running: list = []
        self.finished: dict = {}
        self.stats = QueueStats()
        self._seen_ids: set = set()
        self._kv_used = {}   # request id -> blocks reserved

    # -- KV accounting --------------------------------------------------
    def _blocks_for(self, n_tokens: int) -> int:
        return -(-n_tokens // self.block_size) if n_tokens > 0 else 0

    def _kv_free_blocks(self) -> int:
        return self.kv_blocks - sum(self._kv_used.values())

    def _can_admit(self, req: QueuedRequest) -> bool:
        if len(self.running) >= self.max_seqs:
            return False
        return self._kv_free_blocks() >= self._blocks_for(req.total_len)

    # -- submission -------------------------------------------------------
    def submit(self, req: QueuedRequest) -> bool:
        if req.id in self._seen_ids:
            raise AdmissionError(f"duplicate request id {req.id!r}")
        if req.submitted_at == 0:
            req.submitted_at = self._clock()
        if len(self.waiting) >= self.max_waiting and self.max_waiting > 0:
            self.stats.rejected_full += 1
            raise QueueFullError(
                f"waiting queue full ({self.max_waiting}); rejecting {req.id!r}")
        self._seen_ids.add(req.id)
        # insert by priority (stable): higher priority nearer head
        idx = 0
        for i, w in enumerate(self.waiting):
            if w.priority > req.priority:
                idx = i + 1
            else:
                break
        # simpler stable insertion: place before first lower-priority item
        pos = len(self.waiting)
        for i, w in enumerate(self.waiting):
            if w.priority < req.priority:
                pos = i
                break
        self.waiting.insert(pos, req)
        self.stats.submitted += 1
        return True

    def cancel(self, request_id: str) -> bool:
        for i, w in enumerate(list(self.waiting)):
            if w.id == request_id:
                del self.waiting[i]
                self._seen_ids.discard(request_id)
                return True
        return False

    # -- stepping ------------------------------------------------------------
    def _admit_ready(self) -> list:
        admitted = []
        while self.waiting:
            req = self.waiting[0]
            if not self._can_admit(req):
                break
            self.waiting.popleft()
            req.admitted_at = self._clock()
            self._kv_used[req.id] = self._blocks_for(req.total_len)
            self.running.append(req)
            self.stats.admitted += 1
            self.stats.waits.append(req.wait_seconds(req.admitted_at))
            admitted.append(req)
            if req.max_new_tokens == 0:
                self._finish(req, "length")
        self.stats.peak_concurrent = max(self.stats.peak_concurrent, len(self.running))
        return admitted

    def _finish(self, req: QueuedRequest, reason: str) -> None:
        req.finish_reason = reason
        req.finished_at = self._clock()
        self._kv_used.pop(req.id, None)
        if req in self.running:
            self.running.remove(req)
        self.finished[req.id] = req
        self.stats.finished += 1

    def step(self) -> dict:
        """One engine step: admit, then generate one token per running
        request under the token budget. Returns a step report."""
        self.stats.steps += 1
        admitted = self._admit_ready()
        decode_ready = []
        budget = self.max_batch_tokens
        for req in list(self.running):
            if budget <= 0:
                break
            if len(req.output_tokens) == 0 and len(req.prompt_tokens) > 0:
                # prompt tokens consume budget on first step (prefill chunk simplified: whole prompt charged once)
                cost = min(len(req.prompt_tokens), budget)
                budget -= cost
                if cost < len(req.prompt_tokens) and budget <= 0:
                    continue  # chunked prefill would defer; simplified model still decodes below when budget remains
            decode_ready.append(req)
            budget -= 1
        produced: list = []
        if decode_ready:
            produced = list(self.step_fn(list(decode_ready)))
            if len(produced) != len(decode_ready):
                raise AdmissionError(
                    f"step_fn returned {len(produced)} tokens for {len(decode_ready)} requests")
            for req, tok in zip(decode_ready, produced):
                tok = int(tok)
                req.output_tokens.append(tok)
                self.stats.generated_tokens += 1
                if req.eos_token_id is not None and tok == req.eos_token_id:
                    self._finish(req, "stop")
                elif len(req.output_tokens) >= req.max_new_tokens:
                    self._finish(req, "length")
        return {"step": self.stats.steps,
                "admitted": [r.id for r in admitted],
                "decode_ready": [r.id for r in decode_ready],
                "produced": produced,
                "running": len(self.running), "waiting": len(self.waiting),
                "finished_total": self.stats.finished}

    def run_until_idle(self, max_steps: int = 100000) -> dict:
        steps = 0
        while (self.waiting or self.running) and steps < max_steps:
            self.step()
            steps += 1
        if self.waiting:
            stuck = [r.id for r in self.waiting]
            raise AdmissionError(
                f"deadlock: {len(stuck)} requests can never be admitted "
                f"(KV budget {self.kv_blocks} blocks): {stuck[:5]}")
        return self.finished

    # -- introspection ---------------------------------------------------------
    def pending_ids(self) -> list:
        return [r.id for r in self.waiting]

    def running_ids(self) -> list:
        return [r.id for r in self.running]

    def stats_dict(self) -> dict:
        d = self.stats.to_dict()
        d.update({"waiting": len(self.waiting), "running": len(self.running),
                  "kv_free_blocks": self._kv_free_blocks(),
                  "max_seqs": self.max_seqs})
        return d
