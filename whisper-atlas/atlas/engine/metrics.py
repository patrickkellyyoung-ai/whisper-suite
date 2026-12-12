"""Per-request scheduler telemetry from real timestamps (ATLAS-158).

Every duration is a difference of caller-supplied monotonic timestamps.
Missing marks stay absent. Nothing is sampled from a clock inside this module.
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence


class MetricsError(ValueError):
    pass


def _span(start: Optional[float], end: Optional[float], name: str) -> Optional[float]:
    if start is None or end is None:
        return None
    if end < start:
        raise MetricsError(f"{name} ends before it starts")
    return (end - start) * 1000.0


def request_metrics(
    *,
    queued_at: float,
    dequeued_at: float,
    prefill_done_at: float,
    first_token_at: float,
    finished_at: float,
    completion_tokens: int,
) -> dict:
    if completion_tokens < 1:
        raise MetricsError("completion_tokens must be >= 1")
    for name, value in (
        ("queued_at", queued_at),
        ("dequeued_at", dequeued_at),
        ("prefill_done_at", prefill_done_at),
        ("first_token_at", first_token_at),
        ("finished_at", finished_at),
    ):
        if not isinstance(value, (int, float)):
            raise MetricsError(f"{name} must be a timestamp")
    queue_ms = _span(queued_at, dequeued_at, "queue")
    prefill_ms = _span(dequeued_at, prefill_done_at, "prefill")
    decode_ms = _span(first_token_at, finished_at, "decode")
    ttft_ms = _span(queued_at, first_token_at, "ttft")
    assert queue_ms is not None and prefill_ms is not None and decode_ms is not None and ttft_ms is not None
    if decode_ms == 0:
        tokens_per_second = None
    else:
        tokens_per_second = completion_tokens / (decode_ms / 1000.0)
    return {
        "queue_ms": queue_ms,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "ttft_ms": ttft_ms,
        "tokens_per_second": tokens_per_second,
        "completion_tokens": completion_tokens,
    }


def _self_test() -> None:
    # queued 0.000, dequeue 0.020, prefill done 0.050, first token 0.050, finish 0.250
    row = request_metrics(
        queued_at=1.0,
        dequeued_at=1.02,
        prefill_done_at=1.05,
        first_token_at=1.05,
        finished_at=1.25,
        completion_tokens=10,
    )
    assert abs(row["queue_ms"] - 20.0) < 1e-9
    assert abs(row["prefill_ms"] - 30.0) < 1e-9
    assert abs(row["decode_ms"] - 200.0) < 1e-9
    assert abs(row["ttft_ms"] - 50.0) < 1e-9
    assert abs(row["tokens_per_second"] - 50.0) < 1e-9
    try:
        request_metrics(
            queued_at=2.0,
            dequeued_at=1.0,
            prefill_done_at=3.0,
            first_token_at=3.0,
            finished_at=4.0,
            completion_tokens=1,
        )
        raise AssertionError("rewind must fail")
    except MetricsError:
        pass
    try:
        request_metrics(
            queued_at=0, dequeued_at=0, prefill_done_at=0,
            first_token_at=0, finished_at=1, completion_tokens=0,
        )
        raise AssertionError("zero tokens must fail")
    except MetricsError:
        pass
    print("ATLAS_158_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("metrics.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
