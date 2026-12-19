"""Token accounting and duration-weighted throughput for native ATLAS."""
from __future__ import annotations

import argparse
import json
import sys
import unittest
from collections.abc import Iterable
from dataclasses import dataclass

NS_PER_SECOND = 1_000_000_000


def _rate(tokens: int, elapsed_ns: int) -> float | None:
    return tokens * NS_PER_SECOND / elapsed_ns if elapsed_ns else None


@dataclass(frozen=True)
class UsageSample:
    """One generation. Prefill duration and decode duration are measured separately."""

    prompt_tokens: int
    completion_tokens: int
    prefill_ns: int
    decode_ns: int
    cached_prompt_tokens: int = 0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.cached_prompt_tokens > self.prompt_tokens:
            raise ValueError("cached prompt tokens cannot exceed the prompt count")

    def usage(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cached_prompt_tokens},
        }

    def throughput(self) -> dict:
        return {
            "prompt_tokens_per_second": _rate(self.prompt_tokens - self.cached_prompt_tokens, self.prefill_ns),
            "eval_tokens_per_second": _rate(self.completion_tokens, self.decode_ns),
        }


def summarize(samples: Iterable[UsageSample]) -> dict:
    """Aggregate over known phase durations, not a mean of per-request rates.

    Overlapping request intervals are summed, so the result is a per-phase
    processing rate, not server-wide wall-clock throughput.
    """
    count = prompt = completion = cached = prefill_ns = decode_ns = timed_prompt = timed_eval = 0
    for sample in samples:
        count += 1
        prompt += sample.prompt_tokens
        completion += sample.completion_tokens
        cached += sample.cached_prompt_tokens
        if sample.prefill_ns:
            prefill_ns += sample.prefill_ns
            timed_prompt += sample.prompt_tokens - sample.cached_prompt_tokens
        if sample.decode_ns:
            decode_ns += sample.decode_ns
            timed_eval += sample.completion_tokens
    return {
        "requests": count,
        "usage": UsageSample(prompt, completion, 0, 0, cached).usage(),
        "prompt_throughput_tokens": timed_prompt,
        "eval_throughput_tokens": timed_eval,
        "prompt_tokens_per_second": _rate(timed_prompt, prefill_ns),
        "eval_tokens_per_second": _rate(timed_eval, decode_ns),
    }


class MetricsTests(unittest.TestCase):
    def test_usage_counts_cache_hits_but_prefill_rate_does_not(self):
        sample = UsageSample(200, 36, 250_000_000, 900_000_000, 125)
        self.assertEqual(sample.usage()["total_tokens"], 236)
        self.assertEqual(sample.usage()["prompt_tokens_details"], {"cached_tokens": 125})
        self.assertEqual(sample.throughput(),
                         {"prompt_tokens_per_second": 300.0, "eval_tokens_per_second": 40.0})

    def test_weighted_aggregation_omits_unknown_durations_only_from_rate(self):
        result = summarize(iter([
            UsageSample(100, 10, NS_PER_SECOND, NS_PER_SECOND),
            UsageSample(200, 100, 4 * NS_PER_SECOND, NS_PER_SECOND, 100),
            UsageSample(450, 7, 0, 0),
        ]))
        self.assertEqual(result["requests"], 3)
        self.assertEqual(result["usage"]["total_tokens"], 867)
        self.assertEqual(result["prompt_throughput_tokens"], 200)
        self.assertEqual(result["prompt_tokens_per_second"], 40)
        self.assertEqual(result["eval_tokens_per_second"], 55)

    def test_zero_throughput_differs_from_unknown_and_rejects_bad_counts(self):
        result = UsageSample(10, 0, 1, 0, 10).throughput()
        self.assertEqual(result["prompt_tokens_per_second"], 0)
        self.assertIsNone(result["eval_tokens_per_second"])
        self.assertIsNone(summarize([])["prompt_tokens_per_second"])
        for values in ((True, 1, 1, 1), (10, -1, 1, 1), (5, 1, 1, 1, 6), (0, 0, 1.5, 1)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                UsageSample(*values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", action="store_true", help="summarize UsageSample JSON objects from stdin")
    args = parser.parse_args(argv)
    if args.jsonl:
        def samples() -> Iterable[UsageSample]:
            for number, line in enumerate(sys.stdin, 1):
                if line.strip():
                    try:
                        yield UsageSample(**json.loads(line))
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"line {number}: {exc}") from exc
        try:
            print(json.dumps(summarize(samples()), indent=2))
        except ValueError as exc:
            print(f"Usage metrics: {exc}", file=sys.stderr)
            return 1
        return 0

    if not unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(MetricsTests)
    ).wasSuccessful():
        return 1
    print("ATLAS3_105_R2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
