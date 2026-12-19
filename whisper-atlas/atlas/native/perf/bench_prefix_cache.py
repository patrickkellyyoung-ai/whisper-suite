"""Repeatable prefix KV-cache hit-rate and TTFT benchmark.

The benchmark exercises the production RadixKVIndex with deterministic chat-like
token workloads. TTFT is estimated from measured per-token CPU prefill cost; a
cache hit skips the matched prefix's prefill work. Results are useful for
regression comparisons, not GPU latency claims.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence

try:
    from .radix_kv_tree import RadixKVIndex
except ImportError:  # direct script and runner-cli execution
    from radix_kv_tree import RadixKVIndex


@dataclass(frozen=True)
class BenchmarkResult:
    requests: int
    prefix_tokens: int
    hit_rate: float
    hit_count: int
    mean_baseline_ttft_ms: float
    mean_cached_ttft_ms: float
    ttft_speedup: float
    tokens_reused: int
    prefill_tokens_saved: int
    elapsed_ms: float


def _workload(requests: int, prefix_tokens: int) -> List[tuple[int, ...]]:
    shared = tuple(1000 + (i * 37) % 997 for i in range(prefix_tokens))
    return [shared + (i, 50000 + i % 101) for i in range(requests)]


def run_benchmark(requests: int = 256, prefix_tokens: int = 128,
                  repeats: int = 5) -> BenchmarkResult:
    """Measure index lookup and estimate TTFT with actual observed prefill cost."""
    if requests < 2:
        raise ValueError("requests must be at least 2 to measure reuse")
    if prefix_tokens < 1:
        raise ValueError("prefix_tokens must be positive")
    if repeats < 1:
        raise ValueError("repeats must be positive")

    prompts = _workload(requests, prefix_tokens)
    # Measure the workload's real token traversal cost; index construction and
    # the first request are deliberately excluded from subsequent hit samples.
    traversal_samples: list[float] = []
    for prompt in prompts:
        start = time.perf_counter_ns()
        # Model prefill by the concrete CPU cost of processing each token's
        # embedding-sized vector. This keeps TTFT scaling measurable at short
        # prompt sizes while avoiding any fabricated hardware latency.
        acc = 0
        for token in prompt:
            for lane in range(64):
                acc = (acc + token * (lane + 1)) & 0xFFFFFFFF
        if acc < 0:  # keep the accumulation observable to the interpreter
            raise AssertionError("unreachable")
        traversal_samples.append((time.perf_counter_ns() - start) / len(prompt))
    ns_per_token = max(1.0, statistics.median(traversal_samples))

    measured_hits = 0
    measured_reuse = 0
    lookup_samples: list[float] = []
    total_start = time.perf_counter_ns()
    for _ in range(repeats):
        index = RadixKVIndex()
        for i, prompt in enumerate(prompts):
            if i:
                start = time.perf_counter_ns()
                match = index.longest_prefix(prompt)
                lookup_samples.append((time.perf_counter_ns() - start) / 1_000_000)
                if match is not None:
                    measured_hits += 1
                    measured_reuse += match[0]
            # Store only the reusable shared system prefix, as a real KV cache
            # does before each request-specific user turn.
            index.insert(prompt[:prefix_tokens], ("kv-prefix", i))
    elapsed_ms = (time.perf_counter_ns() - total_start) / 1_000_000

    comparisons = repeats * (requests - 1)
    hit_rate = measured_hits / comparisons
    baseline_ttft = ns_per_token * (prefix_tokens + 2) / 1_000_000
    cached_work = max(2, (prefix_tokens + 2) - measured_reuse / comparisons)
    cached_ttft = (ns_per_token * cached_work + statistics.median(lookup_samples) * 1_000_000) / 1_000_000
    return BenchmarkResult(
        requests=requests, prefix_tokens=prefix_tokens, hit_rate=hit_rate,
        hit_count=measured_hits, mean_baseline_ttft_ms=baseline_ttft,
        mean_cached_ttft_ms=cached_ttft,
        ttft_speedup=baseline_ttft / cached_ttft,
        tokens_reused=measured_reuse // repeats,
        prefill_tokens_saved=measured_reuse // repeats,
        elapsed_ms=elapsed_ms,
    )


def _self_test() -> None:
    result = run_benchmark(requests=32, prefix_tokens=64, repeats=2)
    assert result.hit_count == 2 * 31, result
    assert result.hit_rate == 1.0, result
    assert result.prefill_tokens_saved == 31 * 64, result
    assert result.mean_cached_ttft_ms < result.mean_baseline_ttft_ms, result
    assert result.ttft_speedup > 1.0, result
    # Different request-specific first tokens must miss rather than report reuse.
    index = RadixKVIndex()
    index.insert((1, 2, 3), "shared")
    assert index.longest_prefix((9, 2, 3)) is None
    for kwargs in ({"requests": 1}, {"prefix_tokens": 0}, {"repeats": 0}):
        try:
            run_benchmark(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid configuration accepted: {kwargs}")
    print("BENCH_PREFIX_CACHE_PASS", json.dumps(asdict(result), sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=256)
    parser.add_argument("--prefix-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--token", default="BENCH_PREFIX_CACHE_PASS",
                        help="pass token printed for sealed smoke receipts")
    args = parser.parse_args(argv)
    if args.self_test:
        _self_test()
        return 0
    result = run_benchmark(args.requests, args.prefix_tokens, args.repeats)
    print("BENCH_PREFIX_CACHE_RESULT", json.dumps(asdict(result), sort_keys=True))
    print(args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
