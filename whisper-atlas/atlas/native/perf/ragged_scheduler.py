"""Ragged-batch prefill + decode step scheduler (ATLAS3-126-R2).

Continuous batching for the Whisper ATLAS native engine. Each engine step the
scheduler builds one ragged batch: every running sequence contributes one
decode token, and the remaining token budget admits waiting sequences as
chunked prefill (a long prompt may span several steps). The batch is described
by cu_seqlens offsets, the layout varlen attention kernels expect.

Flow per step:
    batch = sched.step()        # plan: which seqs, how many tokens each
    ... run the forward pass over batch.tokens_flat ...
    sched.commit(batch)         # advance prefill cursors, record decoded tokens

Invariants enforced on every plan:
  * total tokens in a batch <= max_batch_tokens
  * concurrent sequences <= max_seqs (KV slots)
  * a sequence appears at most once per batch
  * decode is scheduled before any prefill chunk (no starvation of decoders)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional


PREFILL = "prefill"
DECODE = "decode"


@dataclass
class Request:
    req_id: str
    prompt_len: int
    max_new_tokens: int
    prefilled: int = 0          # prompt tokens already in the KV cache
    generated: int = 0          # output tokens produced so far
    finished: bool = False

    def __post_init__(self) -> None:
        if self.prompt_len < 1:
            raise ValueError("prompt_len must be >= 1")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")

    @property
    def in_prefill(self) -> bool:
        return self.prefilled < self.prompt_len

    @property
    def kv_len(self) -> int:
        return self.prefilled + self.generated


@dataclass(frozen=True)
class Entry:
    req_id: str
    phase: str       # PREFILL or DECODE
    start: int       # index into the sequence's own token stream
    n_tokens: int


@dataclass
class Batch:
    entries: List[Entry] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(e.n_tokens for e in self.entries)

    @property
    def cu_seqlens(self) -> List[int]:
        """Cumulative offsets: seq i occupies tokens [cu[i], cu[i+1]). Starts at 0."""
        cu = [0]
        for e in self.entries:
            cu.append(cu[-1] + e.n_tokens)
        return cu

    @property
    def num_seqs(self) -> int:
        return len(self.entries)


class RaggedScheduler:
    def __init__(self, max_batch_tokens: int, max_seqs: int) -> None:
        if max_batch_tokens < 1 or max_seqs < 1:
            raise ValueError("max_batch_tokens and max_seqs must be >= 1")
        self.max_batch_tokens = max_batch_tokens
        self.max_seqs = max_seqs
        self.waiting: Deque[Request] = deque()
        self.running: List[Request] = []
        self.finished: Dict[str, Request] = {}
        self._ids: set = set()

    # ------------------------------------------------------------ admission
    def submit(self, req: Request) -> None:
        if req.req_id in self._ids:
            raise ValueError(f"duplicate request id {req.req_id!r}")
        self._ids.add(req.req_id)
        self.waiting.append(req)

    # ------------------------------------------------------------ planning
    def step(self) -> Batch:
        """Plan one ragged batch. Does not mutate sequence progress; call commit()."""
        batch = Batch()
        budget = self.max_batch_tokens

        # 1. Decode: every running, fully prefilled sequence gets one token.
        for req in self.running:
            if req.finished or req.in_prefill:
                continue
            if budget < 1:
                break  # cannot happen when max_seqs <= max_batch_tokens; guard anyway
            batch.entries.append(Entry(req.req_id, DECODE, req.kv_len - 1, 1))
            budget -= 1

        # 2. Continue chunked prefill for sequences already admitted.
        for req in self.running:
            if req.finished or not req.in_prefill or budget < 1:
                continue
            n = min(req.prompt_len - req.prefilled, budget)
            batch.entries.append(Entry(req.req_id, PREFILL, req.prefilled, n))
            budget -= n

        # 3. Admit waiting sequences while KV slots and token budget remain.
        while self.waiting and budget >= 1 and self._active_count() < self.max_seqs:
            req = self.waiting.popleft()
            self.running.append(req)
            n = min(req.prompt_len, budget)
            batch.entries.append(Entry(req.req_id, PREFILL, 0, n))
            budget -= n

        self._check_invariants(batch)
        return batch

    def _active_count(self) -> int:
        return sum(1 for r in self.running if not r.finished)

    def _check_invariants(self, batch: Batch) -> None:
        assert batch.total_tokens <= self.max_batch_tokens, "batch exceeds token budget"
        seen = set()
        for e in batch.entries:
            assert e.req_id not in seen, f"{e.req_id} scheduled twice in one batch"
            seen.add(e.req_id)
        assert len(seen) <= self.max_seqs, "more sequences than KV slots"
        cu = batch.cu_seqlens
        assert all(a < b for a, b in zip(cu, cu[1:])), "cu_seqlens not strictly increasing"

    # ------------------------------------------------------------ commit
    def commit(self, batch: Batch) -> None:
        """Apply the results of a forward pass for this batch."""
        by_id = {r.req_id: r for r in self.running}
        for e in batch.entries:
            req = by_id[e.req_id]
            if e.phase == PREFILL:
                if e.start != req.prefilled:
                    raise ValueError(f"prefill cursor mismatch for {req.req_id}")
                req.prefilled += e.n_tokens
                if not req.in_prefill and req.generated == 0:
                    # Last prompt chunk produces the first output token.
                    req.generated += 1
            else:
                if e.start != req.kv_len - 1:
                    raise ValueError(f"decode position mismatch for {req.req_id}")
                req.generated += 1
            if req.generated >= req.max_new_tokens:
                req.finished = True
        still = []
        for req in self.running:
            if req.finished:
                self.finished[req.req_id] = req
            else:
                still.append(req)
        self.running = still

    # ------------------------------------------------------------ helpers
    @property
    def idle(self) -> bool:
        return not self.waiting and not self.running

    def run_to_completion(self, max_steps: int = 100000) -> List[Batch]:
        """Drive the scheduler until empty. Returns the batches in order."""
        batches = []
        for _ in range(max_steps):
            if self.idle:
                return batches
            batch = self.step()
            if batch.num_seqs == 0:
                raise RuntimeError("scheduler stalled with pending work")
            batches.append(batch)
            self.commit(batch)
        raise RuntimeError("max_steps exceeded")


__all__ = ["Request", "Entry", "Batch", "RaggedScheduler", "PREFILL", "DECODE"]
