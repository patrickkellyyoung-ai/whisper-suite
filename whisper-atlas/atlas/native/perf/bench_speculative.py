"""Exactness and throughput benchmark for the ATLAS speculative controller."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

try:
    from .speculative_ctrl import SpeculativeController
except ImportError:
    from speculative_ctrl import SpeculativeController


@dataclass(frozen=True)
class BenchmarkResult:
    generations: int
    tokens_per_generation: int
    exact_match_rate: float
    target_tokens_per_second: float
    speculative_tokens_per_second: float
    throughput_speedup: float
    target_evaluations: int
    speculative_target_evaluations: int
    speculative_target_rounds: int
    draft_evaluations: int
    acceptance_rate: float
    wall_seconds_target: float
    wall_seconds_speculative: float


def _next_token(context: tuple[int, ...]) -> int:
    """Deterministic context-sensitive token function (four token vocabulary)."""
    return (sum((i + 1) * t for i, t in enumerate(context)) + len(context) * 3) % 4


def _distribution(fn: Callable[[tuple[int, ...]], int], counter: list[int]):
    def predict(context: tuple[int, ...]):
        counter[0] += 1
        token = fn(context)
        return [1.0 if i == token else 0.0 for i in range(4)]
    return predict


def run_benchmark(generations: int = 40, tokens_per_generation: int = 128,
                  k: int = 6, draft_lag: int = 0) -> BenchmarkResult:
    if generations < 1 or tokens_per_generation < 1:
        raise ValueError("generations and tokens_per_generation must be positive")
    if not 1 <= k <= 32:
        raise ValueError("k must be in [1, 32]")
    if draft_lag < 0:
        raise ValueError("draft_lag must be non-negative")

    prompts = [(1, 2, 3, n % 4) for n in range(generations)]
    target_calls = [0]
    target_fn = _distribution(_next_token, target_calls)
    target_outputs: list[list[int]] = []
    start = time.perf_counter()
    for prompt in prompts:
        generated: list[int] = []
        context = tuple(prompt)
        for _ in range(tokens_per_generation):
            token = _next_token(context)
            generated.append(token)
            context += (token,)
        target_outputs.append(generated)
    target_seconds = time.perf_counter() - start
    # Use counter-wrapped target for speculative path so callback invocations
    # are observed independently; predictor work is intentionally identical.
    spec_target_calls, draft_calls = [0], [0]
    spec_target = _distribution(_next_token, spec_target_calls)

    def draft_fn(context: tuple[int, ...]):
        draft_calls[0] += 1
        if draft_lag and len(context) > len(prompts[0]) + draft_lag:
            # Deliberately stale proposal to exercise rejection/correction.
            return [0.0, 1.0, 0.0, 0.0]
        token = _next_token(context)
        return [1.0 if i == token else 0.0 for i in range(4)]

    controller = SpeculativeController(draft_fn, spec_target, k_min=k,
                                       k_max=k, seed=123, greedy=True)
    speculative_outputs: list[list[int]] = []
    start = time.perf_counter()
    for prompt in prompts:
        speculative_outputs.append(controller.generate(
            prompt, tokens_per_generation).tokens)
    spec_seconds = time.perf_counter() - start

    exact = sum(a == b for a, b in zip(target_outputs, speculative_outputs))
    token_count = generations * tokens_per_generation
    if target_calls[0] != 0:
        raise AssertionError("target-only oracle unexpectedly invoked callback")
    target_eval_count = token_count
    spec_target_eval_count = spec_target_calls[0]
    draft_eval_count = draft_calls[0]
    return BenchmarkResult(
        generations, tokens_per_generation, exact / generations,
        token_count / max(target_seconds, 1e-12),
        token_count / max(spec_seconds, 1e-12),
        target_seconds / max(spec_seconds, 1e-12),
        target_eval_count, spec_target_eval_count, draft_eval_count,
        controller.stats.rounds,
        controller.stats.acceptance_rate, target_seconds, spec_seconds,
    )


def _self_test() -> None:
    matched = run_benchmark(generations=8, tokens_per_generation=48, k=5)
    assert matched.exact_match_rate == 1.0, matched
    assert matched.draft_evaluations > 0 and matched.speculative_target_evaluations > 0
    assert matched.speculative_target_rounds < matched.target_evaluations
    rejected = run_benchmark(generations=8, tokens_per_generation=48, k=5, draft_lag=2)
    assert rejected.exact_match_rate == 1.0, rejected
    assert rejected.acceptance_rate < matched.acceptance_rate, (matched, rejected)
    for kwargs in ({"generations": 0}, {"tokens_per_generation": 0}, {"k": 33}, {"draft_lag": -1}):
        try:
            run_benchmark(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid configuration accepted: {kwargs}")
    print("BENCH_SPECULATIVE_PASS", json.dumps({"matched": asdict(matched),
                                                  "rejection_case": asdict(rejected)}, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--draft-lag", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--token", default="BENCH_SPECULATIVE_PASS")
    args = parser.parse_args(argv)
    if args.self_test:
        _self_test()
    else:
        print("BENCH_SPECULATIVE_RESULT", json.dumps(asdict(run_benchmark(
            args.generations, args.tokens, args.k, args.draft_lag)), sort_keys=True))
        print(args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
