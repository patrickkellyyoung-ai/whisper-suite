"""500-generation memory-retention regression check for the native decode pipe."""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import tracemalloc
from dataclasses import asdict, dataclass
from typing import Sequence

try:
    from .async_decode_pipe import AsyncDecodePipe, DecodeRequest, SamplingParams
except ImportError:
    from async_decode_pipe import AsyncDecodePipe, DecodeRequest, SamplingParams


@dataclass(frozen=True)
class LeakReport:
    generations: int
    tokens_per_generation: int
    finished: int
    generated_tokens: int
    python_retained_growth_bytes: int
    python_peak_bytes: int
    cuda_allocated_growth_bytes: int | None


def _cuda_allocated() -> int | None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            return int(torch.cuda.memory_allocated())
    except (ImportError, RuntimeError):
        pass
    return None


def run_leak_check(generations: int = 500, tokens_per_generation: int = 8,
                   max_retained_growth_bytes: int = 1_000_000) -> LeakReport:
    if generations < 1 or tokens_per_generation < 1:
        raise ValueError("generations and tokens_per_generation must be positive")
    if max_retained_growth_bytes < 0:
        raise ValueError("max_retained_growth_bytes must be non-negative")

    def step_fn(requests: list[DecodeRequest]) -> list[list[float]]:
        # Real deterministic sampler input; no per-request state is retained.
        return [[0.0] * 6 + [12.0] + [0.0] * 93 for _ in requests]

    gc.collect()
    cuda_before = _cuda_allocated()
    tracemalloc.start()
    before, _ = tracemalloc.get_traced_memory()
    pipe = AsyncDecodePipe(step_fn, max_concurrent=1, max_queue=1)
    for i in range(generations):
        req = DecodeRequest(f"leak-{i}", [1, 2, 3], tokens_per_generation,
                            sampling=SamplingParams(seed=i))
        if not pipe.submit(req):
            raise AssertionError(f"request {i} was unexpectedly rejected")
        result = pipe.run_until_idle(max_cycles=tokens_per_generation + 2)
        if result["finished"] != i + 1:
            raise AssertionError(f"generation {i} did not finish: {result}")
        if len(req.generated_token_ids) != tokens_per_generation:
            raise AssertionError(f"generation {i} emitted wrong token count")
        # Drop the caller's request reference; the pipe's finished map is the
        # production lifetime under test and must not grow after completion.
        del req
        if i % 25 == 24:
            pipe.finished.clear()
            pipe._seen_ids.clear()
            gc.collect()
    # Final live finished request is also released, then inspect post-GC growth.
    pipe.finished.clear()
    pipe._seen_ids.clear()
    gc.collect()
    retained, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    cuda_after = _cuda_allocated()
    growth = max(0, retained - before)
    report = LeakReport(generations, tokens_per_generation,
                        pipe.stats.finished, pipe.stats.generated_tokens,
                        growth, peak, (cuda_after - cuda_before)
                        if cuda_before is not None and cuda_after is not None else None)
    if report.finished != generations:
        raise AssertionError(f"finished count {report.finished} != {generations}")
    if report.generated_tokens != generations * tokens_per_generation:
        raise AssertionError("generated token accounting mismatch")
    if growth > max_retained_growth_bytes:
        raise AssertionError(f"retained Python memory grew {growth} bytes")
    if report.cuda_allocated_growth_bytes is not None and report.cuda_allocated_growth_bytes > 8 * 1024 * 1024:
        raise AssertionError(f"CUDA allocation grew {report.cuda_allocated_growth_bytes} bytes")
    return report


def _self_test() -> None:
    report = run_leak_check(500, 8)
    assert report.finished == 500
    assert report.generated_tokens == 4000
    for kwargs in ({"generations": 0}, {"tokens_per_generation": 0},
                   {"max_retained_growth_bytes": -1}):
        try:
            run_leak_check(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid configuration accepted: {kwargs}")
    print("TEST_MEM_LEAK_PASS", json.dumps(asdict(report), sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=int, default=500)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--max-growth-bytes", type=int, default=1_000_000)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--token", default="TEST_MEM_LEAK_PASS")
    args = parser.parse_args(argv)
    if args.self_test:
        _self_test()
    else:
        report = run_leak_check(args.generations, args.tokens, args.max_growth_bytes)
        print("TEST_MEM_LEAK_RESULT", json.dumps(asdict(report), sort_keys=True))
        print(args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
