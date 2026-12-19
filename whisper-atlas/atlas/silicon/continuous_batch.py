"""SILICON-096: Continuous Batching Scheduler (5+ concurrent swarm slots, Paged KV).

A vLLM-style continuous-batching engine core in pure Python (the
scheduling/page-table logic is hardware-independent; the token
producer is injected, so the same scheduler drives the NVRTC CUDA
bridge or a CPU fake in tests):

* :class:`PagedKVCache` - block-table KV cache: fixed-size token
  blocks, per-sequence block tables, free-list reuse, allocation on
  append as sequences cross block boundaries.
* :class:`ContinuousBatchScheduler` - admits requests into at most
  ``max_seqs`` concurrent slots as KV blocks allow, runs chunked
  prefill under a per-step token budget, then one decode token per
  running sequence per step.  Finished sequences free their slot and
  KV blocks immediately and pending requests are admitted mid-run
  (continuous batching, no waiting for the whole batch).
* Deterministic accounting: peak concurrency, steps, generated
  tokens, and KV block usage are exposed on ``scheduler.stats``.

>>> sched = ContinuousBatchScheduler(max_seqs=5, kv_blocks=64, block_size=16)
... results = sched.run([BatchRequest("a", (1, 2, 3), max_new_tokens=4)],
...                     step_fn=lambda seqs: [s.tokens[-1] + 1 for s in seqs])
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

__all__ = [
    "PagedKVCache", "ContinuousBatchScheduler", "BatchRequest",
    "BatchResult", "SeqState", "KVFullError", "SchedulerError",
]


class SchedulerError(RuntimeError):
    pass


class KVFullError(SchedulerError):
    pass


# --------------------------------------------------------------------------
# Paged KV cache
# --------------------------------------------------------------------------
class PagedKVCache:
    """Block-table KV cache with per-sequence logical->physical mapping."""

    def __init__(self, num_blocks: int, block_size: int = 16):
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free: list = list(range(num_blocks - 1, -1, -1))
        self._tables: dict = {}   # seq_id -> [block ids]
        self._lengths: dict = {}  # seq_id -> token count

    def _blocks_needed(self, n_tokens: int) -> int:
        return -(-n_tokens // self.block_size) if n_tokens > 0 else 0

    def can_allocate(self, n_tokens: int) -> bool:
        return len(self._free) >= self._blocks_needed(n_tokens)

    def allocate(self, seq_id: str, n_tokens: int, reserve_tokens: int = 0) -> list:
        """Allocate blocks for `n_tokens` plus optional growth reserve
        (decode headroom reserved at admission, vLLM-style)."""
        need = self._blocks_needed(n_tokens + reserve_tokens)
        if len(self._free) < need:
            raise KVFullError(
                f"KV cache full: need {need} blocks, have {len(self._free)}")
        table = [self._free.pop() for _ in range(need)]
        self._tables[seq_id] = table
        self._lengths[seq_id] = n_tokens
        return list(table)

    def append_token(self, seq_id: str) -> int:
        """Register one more token for a live sequence; returns its block id,
        allocating a fresh block when crossing a block boundary."""
        if seq_id not in self._tables:
            raise SchedulerError(f"append_token for unknown sequence {seq_id!r}")
        length = self._lengths[seq_id]
        block_idx = length // self.block_size
        if block_idx >= len(self._tables[seq_id]):
            if not self._free:
                raise KVFullError("KV cache full: cannot allocate growth block")
            self._tables[seq_id].append(self._free.pop())
        self._lengths[seq_id] = length + 1
        return self._tables[seq_id][block_idx]

    def free(self, seq_id: str) -> None:
        table = self._tables.pop(seq_id, None)
        self._lengths.pop(seq_id, None)
        if table:
            self._free.extend(table)

    def block_table(self, seq_id: str) -> list:
        return list(self._tables.get(seq_id, []))

    def length(self, seq_id: str) -> int:
        return self._lengths.get(seq_id, 0)

    def stats(self) -> dict:
        used = self.num_blocks - len(self._free)
        return {"num_blocks": self.num_blocks, "block_size": self.block_size,
                "used_blocks": used, "free_blocks": len(self._free),
                "live_sequences": len(self._tables)}


# --------------------------------------------------------------------------
# Scheduler
# --------------------------------------------------------------------------
@dataclass
class BatchRequest:
    id: str
    prompt_tokens: tuple = ()
    max_new_tokens: int = 16
    eos_token_id: Optional[int] = None


@dataclass
class SeqState:
    request: BatchRequest
    tokens: list = field(default_factory=list)      # prompt + generated
    num_computed: int = 0                            # prefill progress
    generated: int = 0
    phase: str = "waiting"                           # waiting|prefill|decode|finished
    finish_reason: Optional[str] = None


@dataclass
class BatchResult:
    id: str
    output_tokens: list
    finish_reason: str                              # "stop" | "length"
    steps_to_finish: int = 0


class ContinuousBatchScheduler:
    def __init__(self, max_seqs: int = 8, max_batch_tokens: int = 256,
                 kv_blocks: int = 1024, block_size: int = 16):
        if max_seqs < 1:
            raise ValueError(f"max_seqs must be >= 1, got {max_seqs}")
        if max_batch_tokens < 1:
            raise ValueError(f"max_batch_tokens must be >= 1, got {max_batch_tokens}")
        self.max_seqs = max_seqs
        self.max_batch_tokens = max_batch_tokens
        self.kv = PagedKVCache(kv_blocks, block_size)
        self.stats = {"steps": 0, "peak_concurrent": 0, "peak_kv_blocks": 0,
                      "generated_tokens": 0, "admitted": 0, "finished": 0}

    def run(self, requests: Iterable[BatchRequest],
            step_fn: Callable[[list], list]) -> dict:
        """Run all requests to completion.

        step_fn(states) is called once per engine step with the
        decode-ready SeqStates and must return one next token per
        state (same order).  Returns {request_id: BatchResult}.
        """
        pending = list(requests)
        seen_ids = set()
        for req in pending:
            if req.id in seen_ids:
                raise SchedulerError(f"duplicate request id {req.id!r}")
            seen_ids.add(req.id)
        states: dict = {}
        running: list = []          # SeqState in admission order
        results: dict = {}
        step_no = 0

        def admit():
            while pending and len(running) < self.max_seqs:
                req = pending[0]
                total = len(req.prompt_tokens) + req.max_new_tokens
                if not self.kv.can_allocate(total):
                    break
                pending.pop(0)
                self.kv.allocate(req.id, len(req.prompt_tokens),
                                 reserve_tokens=req.max_new_tokens)
                st = SeqState(request=req, tokens=list(req.prompt_tokens),
                              phase="prefill")
                states[req.id] = st
                running.append(st)
                self.stats["admitted"] += 1
                if req.max_new_tokens == 0:
                    st.phase = "finished"
                    st.finish_reason = "length"
                    results[req.id] = BatchResult(req.id, [], "length", 0)
                    self.kv.free(req.id)
                    running.remove(st)
                    self.stats["finished"] += 1

        admit()
        while running:
            step_no += 1
            self.stats["steps"] = step_no
            self.stats["peak_concurrent"] = max(
                self.stats["peak_concurrent"], len(running))
            used = self.kv.stats()["used_blocks"]
            self.stats["peak_kv_blocks"] = max(self.stats["peak_kv_blocks"], used)

            budget = self.max_batch_tokens
            decode_ready: list = []
            for st in list(running):
                if budget <= 0:
                    break
                if st.phase == "prefill":
                    total = len(st.request.prompt_tokens)
                    take = min(total - st.num_computed, budget)
                    st.num_computed += take
                    budget -= take
                    if st.num_computed >= total:
                        st.phase = "decode"
                elif st.phase == "decode":
                    decode_ready.append(st)
                    budget -= 1

            if decode_ready:
                produced = list(step_fn(list(decode_ready)))
                if len(produced) != len(decode_ready):
                    raise SchedulerError(
                        f"step_fn returned {len(produced)} tokens for "
                        f"{len(decode_ready)} sequences")
                for st, tok in zip(decode_ready, produced):
                    self.kv.append_token(st.request.id)
                    st.tokens.append(int(tok))
                    st.generated += 1
                    self.stats["generated_tokens"] += 1
                    req = st.request
                    if req.eos_token_id is not None and int(tok) == req.eos_token_id:
                        reason = "stop"
                    elif st.generated >= req.max_new_tokens:
                        reason = "length"
                    else:
                        continue
                    st.phase = "finished"
                    st.finish_reason = reason
                    results[req.id] = BatchResult(
                        req.id, st.tokens[len(req.prompt_tokens):], reason, step_no)
                    self.kv.free(req.id)
                    running.remove(st)
                    self.stats["finished"] += 1
            admit()
            if not running and pending:
                raise SchedulerError(
                    "deadlock: pending requests cannot be admitted "
                    "(KV cache too small for the next prompt)")
        # max_new_tokens == 0 requests finished during admit() are in results;
        # any still pending here would have raised above via the deadlock check
        # only when running became empty mid-loop; guard the tail case:
        if pending:
            raise SchedulerError(
                "deadlock: pending requests could not be admitted (KV full)")
        return results
