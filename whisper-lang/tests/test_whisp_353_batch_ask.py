"""WHISP-353 acceptance tests: parallel batch AI inference.

Every test drives the real ``ask_batch`` with real threads: the handlers sleep,
count concurrent entrants, raise, and record the options they were given. No
model is ever contacted, and nothing here asserts a stubbed return value.
"""

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whisper_lang.ai.batch_ask import (  # noqa: E402
    CANCELLED,
    BatchAskError,
    BatchItem,
    BatchResult,
    ask_batch,
)
from whisper_lang.ai.mock_provider import MockProvider  # noqa: E402


class Recorder:
    """A provider handler that records timing, threads and options."""

    def __init__(self, delay=0.03, fail=(), delays=None):
        self.delay = delay
        self.fail = set(fail)
        self.delays = delays or {}
        self.calls = []
        self.threads = []
        self.lock = threading.Lock()
        self.live = 0
        self.peak = 0

    def __call__(self, prompt, options=None):
        options = options or {}
        with self.lock:
            self.live += 1
            self.peak = max(self.peak, self.live)
            self.calls.append((prompt, dict(options)))
            self.threads.append(threading.get_ident())
        try:
            time.sleep(self.delays.get(prompt, self.delay))
            if prompt in self.fail:
                raise RuntimeError(f"provider rejected {prompt}")
            return f"answer to {prompt}"
        finally:
            with self.lock:
                self.live -= 1


def test_batch_runs_in_parallel_with_bounded_concurrency():
    handler = Recorder(delay=0.05)
    prompts = [f"p{i}" for i in range(8)]

    started = time.perf_counter()
    result = ask_batch(prompts, concurrency=4, runtime=handler)
    elapsed = time.perf_counter() - started

    assert result.ok
    assert len(result) == 8
    assert result.peak_concurrency == 4, "must fill all four lanes"
    assert handler.peak == 4, "the provider saw four simultaneous calls"
    assert elapsed < 8 * 0.05, f"no parallelism: {elapsed:.3f}s for 8x50ms of work"
    assert len(set(handler.threads)) >= 2, "work really ran on several threads"


def test_results_preserve_input_order_when_completion_order_differs():
    # Later prompts finish first, so ordered output cannot be an accident.
    prompts = ["slow", "medium", "fast"]
    handler = Recorder(delays={"slow": 0.15, "medium": 0.08, "fast": 0.01})

    result = ask_batch(prompts, concurrency=3, runtime=handler)

    assert [item.prompt for item in result.items] == prompts
    assert [item.index for item in result.items] == [0, 1, 2]
    assert result.texts() == ["answer to slow", "answer to medium", "answer to fast"]
    assert result.duration_s >= 0.15, "the slow prompt still had to finish"


def test_concurrency_one_is_serial():
    handler = Recorder(delay=0.02)
    result = ask_batch(["a", "b", "c"], concurrency=1, runtime=handler)

    assert result.peak_concurrency == 1
    assert handler.peak == 1
    assert result.ok


def test_failure_is_isolated_to_one_item():
    handler = Recorder(delay=0.01, fail={"bad"})
    result = ask_batch(["one", "bad", "three"], concurrency=3, runtime=handler)

    assert not result.ok
    assert [item.ok for item in result.items] == [True, False, True]
    assert result.items[0].text == "answer to one"
    assert result.items[2].text == "answer to three"
    assert "provider rejected bad" in result.items[1].error
    assert len(result.successes) == 2 and len(result.failures) == 1


def test_retries_recover_a_flaky_prompt():
    attempts = {"count": 0}

    def flaky(prompt, options=None):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TimeoutError("rate limited")
        return f"recovered:{prompt}"

    result = ask_batch(["only"], concurrency=1, runtime=flaky, retries=2)

    assert result.ok
    assert attempts["count"] == 3
    assert result.items[0].attempts == 3
    assert result.items[0].text == "recovered:only"


def test_retries_exhausted_record_attempt_count():
    handler = Recorder(delay=0, fail={"never"})
    result = ask_batch(["never"], concurrency=1, runtime=handler, retries=2)

    assert not result.ok
    assert len(handler.calls) == 3, "one try plus two retries"
    assert result.items[0].attempts == 3
    assert result.items[0].cancelled is False


def test_fail_fast_cancels_pending_prompts():
    handler = Recorder(delay=0.05, fail={"boom"})
    prompts = ["boom", "b", "c", "d", "e"]

    result = ask_batch(prompts, concurrency=1, runtime=handler, fail_fast=True)

    assert len(result) == 5, "every prompt is reported, never dropped"
    assert result.items[0].ok is False
    cancelled = [item for item in result.items[1:] if item.cancelled]
    assert cancelled, "unstarted prompts must be reported as cancelled"
    assert all(item.error == CANCELLED for item in cancelled)
    assert len(handler.calls) < len(prompts), "fail_fast must stop sending prompts"


def test_options_are_forwarded_to_every_prompt():
    handler = Recorder(delay=0)
    ask_batch(["x", "y", "z"], concurrency=2, runtime=handler, temperature=0.2, model="small")

    assert len(handler.calls) == 3
    for _prompt, options in handler.calls:
        assert options == {"temperature": 0.2, "model": "small"}


def test_offline_default_runtime_reports_each_item_without_raising():
    result = ask_batch(["anything", "else"], concurrency=2)

    assert not result.ok
    assert all("No AI provider configured" in item.error for item in result.items)


def test_invalid_batches_are_rejected():
    with pytest.raises(BatchAskError, match="not a single string"):
        ask_batch("one prompt", concurrency=2)
    with pytest.raises(BatchAskError, match="empty"):
        ask_batch(["ok", "   "], concurrency=2)
    with pytest.raises(BatchAskError, match="at least 1"):
        ask_batch(["a"], concurrency=0)
    with pytest.raises(BatchAskError, match="must be an int"):
        ask_batch(["a"], concurrency="4")
    with pytest.raises(BatchAskError, match="retries must be"):
        ask_batch(["a"], concurrency=1, retries=-1)
    with pytest.raises(BatchAskError, match="runtime must be"):
        ask_batch(["a"], concurrency=1, runtime=object())
    with pytest.raises(BatchAskError, match="expected str"):
        ask_batch(["a", 42], concurrency=1)


def test_empty_batch_is_a_clean_no_op():
    result = ask_batch([], concurrency=4)

    assert isinstance(result, BatchResult)
    assert len(result) == 0 and result.ok
    assert result.texts() == []
    assert result.peak_concurrency == 0


def test_result_helpers_summarise_the_run():
    handler = Recorder(delay=0, fail={"bad"})
    result = ask_batch(["good", "bad"], concurrency=2, runtime=handler)

    assert result.texts() == ["answer to good", ""]
    assert [item.index for item in result.failures] == [1]
    payload = result.as_dict()
    assert payload["ok"] is False
    assert payload["ok_count"] == 1 and payload["failed_count"] == 1
    assert payload["items"][0]["text"] == "answer to good"
    assert payload["concurrency"] == 2
    assert payload["peak_concurrency"] >= 1
    with pytest.raises(BatchAskError, match="1 of 2 prompts failed"):
        result.raise_for_failures()

    clean = ask_batch(["fine"], concurrency=1, runtime=handler)
    clean.raise_for_failures()  # must not raise


def test_mock_provider_batch_matches_single_asks():
    provider = MockProvider()
    prompts = ["alpha", "beta", "gamma", "delta"]
    expected = {p: provider.complete(p) for p in prompts}
    provider.calls.clear()

    result = ask_batch(
        prompts, concurrency=2, runtime=lambda prompt, options: provider.complete(prompt)
    )

    assert result.ok
    assert result.texts() == [expected[p] for p in prompts]
    assert sorted(provider.prompts()) == sorted(prompts)


def test_item_and_result_are_immutable_value_objects():
    item = BatchItem(index=0, prompt="p", ok=True, text="t")
    with pytest.raises(Exception):
        item.text = "changed"  # frozen dataclass
    assert item.cancelled is False
    assert item.as_dict()["index"] == 0
    empty = BatchResult(items=(), concurrency=4, duration_s=0.0)
    assert empty.ok and len(empty) == 0


if __name__ == "__main__":
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-353 PASS")
    raise SystemExit(code)
