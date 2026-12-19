"""Benchmark TTFT and token throughput for a registered ATLAS model alias."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import sys
import time
from typing import Any, Callable

from atlas.api.app import AtlasRuntimeManager


@dataclass(frozen=True)
class GenerationMeasurement:
    ttft_seconds: float
    total_seconds: float
    generated_tokens: int
    stream_chunks: int
    tokens_per_second: float
    token_count_source: str


def measure_stream(runtime: Any, alias: str, prompt: str, *, max_tokens: int = 32,
                   clock: Callable[[], float] = time.perf_counter) -> GenerationMeasurement:
    """Measure actual first output and runtime token-counter throughput for one run."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be nonempty")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    before = getattr(runtime, "total_tokens_generated", None)
    if isinstance(before, bool) or not isinstance(before, int):
        raise TypeError("runtime must expose an integer total_tokens_generated counter")
    started = clock()
    first_output = None
    chunks = 0
    for chunk in runtime.generate_chat_stream(alias, [{"role": "user", "content": prompt}],
                                              max_tokens=max_tokens, temperature=0.0):
        if first_output is None:
            first_output = clock()
        if not isinstance(chunk, str):
            raise TypeError("runtime stream chunks must be strings")
        chunks += 1
    ended = clock()
    if first_output is None or chunks == 0:
        raise RuntimeError("model produced no output chunks")
    total = ended - started
    ttft = first_output - started
    tokens = runtime.total_tokens_generated - before
    if total <= 0 or ttft < 0 or tokens <= 0:
        raise RuntimeError("runtime returned invalid timing or token counters")
    generation_time = max(total - ttft, 1e-12)
    return GenerationMeasurement(ttft, total, tokens, chunks, tokens / generation_time,
                                 "AtlasRuntimeManager.total_tokens_generated")


def benchmark_alias(alias: str, *, prompt: str = "Explain what this model can do in one sentence.",
                    max_tokens: int = 32, repeats: int = 3,
                    runtime_factory: Callable[[], Any] = AtlasRuntimeManager) -> dict[str, Any]:
    if not isinstance(alias, str) or not alias.strip():
        raise ValueError("model alias must be nonempty")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 1 <= repeats <= 20:
        raise ValueError("repeats must be between 1 and 20")
    runtime = runtime_factory()
    loaded = False
    try:
        runtime.load_model(alias)
        loaded = True
        measurements = [measure_stream(runtime, alias, prompt, max_tokens=max_tokens)
                        for _ in range(repeats)]
        return {
            "alias": alias,
            "device": getattr(runtime._loaded.get(alias), "device", "runtime-managed"),
            "max_tokens": max_tokens,
            "repeats": repeats,
            "measurements": [asdict(row) for row in measurements],
            "mean_ttft_seconds": sum(row.ttft_seconds for row in measurements) / repeats,
            "mean_tokens_per_second": sum(row.tokens_per_second for row in measurements) / repeats,
            "note": "Measurements use real runtime generation and its token counter; no synthetic token estimate is applied.",
        }
    finally:
        if loaded:
            runtime.unload_model(alias)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atlas silicon bench", description=__doc__)
    parser.add_argument("alias", help="registered ATLAS model alias")
    parser.add_argument("--prompt", default="Explain what this model can do in one sentence.")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = benchmark_alias(args.alias, prompt=args.prompt, max_tokens=args.max_tokens, repeats=args.repeats)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"Model: {report['alias']} ({report['device']})")
        for index, run in enumerate(report["measurements"], 1):
            print(f"run {index}: TTFT {run['ttft_seconds']:.4f}s, "
                  f"{run['tokens_per_second']:.2f} tokens/s ({run['generated_tokens']} tokens)")
        print(f"mean: TTFT {report['mean_ttft_seconds']:.4f}s, "
              f"{report['mean_tokens_per_second']:.2f} tokens/s")
    print("SILICON-124 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
