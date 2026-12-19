"""Compare observed local and cloud generation latency and estimated spend."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from typing import Iterable

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.contracts import GenerationResponse
from apex.providers.cost_router import CostRouter, ProviderCost


@dataclass(frozen=True)
class UsageSample:
    provider: str
    model: str
    is_local: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost: float


class CostTracker:
    """Keep the most recent successful generations across configured routes.

    Cloud estimates use explicit input/output price cards. Local estimates use
    measured wall time times the configured hourly rate, not a token/s guess.
    No prompts, completions, or provider credentials are retained.
    """

    def __init__(self, prices: Iterable[ProviderCost], *, capacity: int = 1024, currency: str = "USD"):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        currency = currency.strip().upper()
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ValueError("currency must be a three-letter code")
        self._prices = {}
        for price in prices:
            route = (price.provider, price.model)
            if not all(name.strip() for name in route) or route in self._prices:
                raise ValueError(f"missing or duplicate pricing route {route!r}")
            rates = (price.input_per_million, price.output_per_million, price.compute_hourly_rate)
            if not all(math.isfinite(rate) and rate >= 0 for rate in rates):
                raise ValueError(f"non-finite or negative rate for {route!r}")
            self._prices[route] = price
        self._router = CostRouter(currency=currency)
        self._samples: deque[UsageSample] = deque(maxlen=capacity)
        self._lock = Lock()

    def record(self, response: GenerationResponse) -> UsageSample:
        route = (response.provider, response.model)
        price = self._prices.get(route)
        if price is None:
            raise ValueError(f"no configured price for provider/model {route!r}")
        prompt, completion = response.prompt_tokens, response.completion_tokens
        if any(type(tokens) is not int or tokens < 0 for tokens in (prompt, completion)):
            raise ValueError("token counts must be non-negative integers")
        latency = response.latency_ms
        if isinstance(latency, bool) or not math.isfinite(latency) or latency < 0:
            raise ValueError("latency_ms must be finite and non-negative")
        estimate = self._router.estimate(replace(price, tokens_per_second=None), prompt, completion)
        local_compute = latency / 3_600_000 * price.compute_hourly_rate if price.is_local else 0.0
        cost = estimate.total_cost + local_compute
        if not math.isfinite(cost):
            raise ValueError("estimated cost exceeds numeric range")
        sample = UsageSample(*route, price.is_local, prompt, completion, latency, cost)
        with self._lock:
            self._samples.append(sample)
        return sample

    @staticmethod
    def _summary(items: list[UsageSample]) -> dict:
        latencies = sorted(item.latency_ms for item in items)
        return {
            "requests": len(items),
            "prompt_tokens": sum(item.prompt_tokens for item in items),
            "completion_tokens": sum(item.completion_tokens for item in items),
            "estimated_cost": math.fsum(item.cost for item in items),
            "median_latency_ms": statistics.median(latencies) if latencies else None,
            "p95_latency_ms": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
        }

    def comparison(self) -> dict:
        with self._lock:
            samples = list(self._samples)
        groups = defaultdict(list)
        for item in samples:
            groups[(item.provider, item.model)].append(item)
        return {
            "currency": self._router.currency,
            "local": self._summary([item for item in samples if item.is_local]),
            "cloud": self._summary([item for item in samples if not item.is_local]),
            "routes": [
                {"provider": provider, "model": model, "local": items[0].is_local, **self._summary(items)}
                for (provider, model), items in sorted(groups.items())
            ],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, help="JSON array of ProviderCost price cards")
    parser.add_argument("--usage", type=Path, help="JSON Lines of provider, model, token counts, and latency_ms")
    parser.add_argument("--capacity", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.prices is None and args.usage is None:
        import unittest

        suite = unittest.defaultTestLoader.discover(str(Path(__file__).parent), pattern="test_apex2_080_cost_tracker.py")
        if suite.countTestCases() == 0 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            return 1
        print("APEX2_080_OK: measured local and token-priced cloud usage compared")
        return 0
    if args.prices is None or args.usage is None:
        parser.error("--prices and --usage are required together")
    try:
        prices = json.loads(args.prices.read_text(encoding="utf-8"))
        tracker = CostTracker([ProviderCost(**row) for row in prices], capacity=args.capacity)
        with args.usage.open(encoding="utf-8") as usage:
            for number, line in enumerate(usage, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    tracker.record(GenerationResponse(
                        content="", provider=row["provider"], model=row["model"],
                        prompt_tokens=row["prompt_tokens"], completion_tokens=row["completion_tokens"],
                        latency_ms=row["latency_ms"],
                    ))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{args.usage}:{number}: {exc}") from exc
        print(json.dumps(tracker.comparison(), indent=2, allow_nan=False))
    except (OSError, OverflowError, TypeError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
