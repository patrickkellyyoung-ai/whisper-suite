"""WHISP-353: parallel batch AI inference -- ``ask_batch(prompts, concurrency=4)``.

One prompt at a time is the slowest way to use a model: a hundred independent
questions still cost a hundred round trips end to end. :func:`ask_batch` fans
the prompts out over a bounded worker pool, keeps every answer in input order,
and reports per-item failures instead of losing the whole batch to one bad
request.

Nothing here re-implements transport: each prompt is handed to an
:class:`whisper_lang.ai.ask_runtime.AskRuntime` (or any object with the same
``ask(prompt, **options) -> AskResponse`` shape), so providers, caching and
budgeting behave exactly as they do for a single ``ask`` expression.

```python
from whisper_lang.ai.batch_ask import ask_batch

result = ask_batch(["summarise A", "summarise B", "summarise C"], concurrency=4)
for item in result.items:
    print(item.index, item.ok, item.text or item.error)
```

Guarantees
----------
* **Order** -- ``result.items[i]`` always belongs to ``prompts[i]``, whatever
  order the workers finish in.
* **Bounded parallelism** -- at most ``concurrency`` calls are in flight at
  once, and ``result.peak_concurrency`` reports what was actually reached.
* **Isolation** -- an exception or an ``ok=False`` answer fails that item only;
  the rest of the batch still runs.
* **Retries** -- ``retries=n`` re-asks a failed item up to ``n`` extra times
  and records the attempt count.
* **Cancellation** -- ``fail_fast=True`` stops handing out new prompts after
  the first failure and marks the untouched ones as cancelled.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .ask_runtime import AskResponse, AskRuntime

DEFAULT_CONCURRENCY = 4

#: Reason recorded for prompts skipped because a sibling failed under
#: ``fail_fast=True``.
CANCELLED = "cancelled: another prompt in the batch failed"


class BatchAskError(ValueError):
    """Raised for an unusable batch request (bad prompts or concurrency)."""


@dataclass(frozen=True)
class BatchItem:
    """The outcome of one prompt in a batch.

    ``index`` is the prompt's position in the batch, so callers can zip results
    back onto their own inputs without trusting completion order.
    """

    index: int
    prompt: str
    ok: bool
    text: str = ""
    error: Optional[str] = None
    model: str = ""
    attempts: int = 1
    duration_s: float = 0.0

    @property
    def cancelled(self) -> bool:
        return self.error == CANCELLED

    def as_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "prompt": self.prompt,
            "ok": self.ok,
            "text": self.text,
            "error": self.error,
            "model": self.model,
            "attempts": self.attempts,
            "duration_s": round(self.duration_s, 6),
        }


@dataclass(frozen=True)
class BatchResult:
    """Everything a batch run produced, plus how it was run."""

    items: Tuple[BatchItem, ...]
    concurrency: int
    duration_s: float
    peak_concurrency: int = 0

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def __getitem__(self, index: int) -> BatchItem:
        return self.items[index]

    @property
    def ok(self) -> bool:
        """True when every prompt in the batch succeeded."""
        return all(item.ok for item in self.items)

    @property
    def successes(self) -> Tuple[BatchItem, ...]:
        return tuple(item for item in self.items if item.ok)

    @property
    def failures(self) -> Tuple[BatchItem, ...]:
        return tuple(item for item in self.items if not item.ok)

    def texts(self) -> List[str]:
        """Answers in input order; failed items contribute an empty string."""
        return [item.text if item.ok else "" for item in self.items]

    def raise_for_failures(self) -> None:
        """Raise :class:`BatchAskError` if any prompt (or cancellation) failed."""
        if self.ok:
            return
        broken = ", ".join(
            f"#{item.index} {item.error or 'failed'}" for item in self.failures
        )
        raise BatchAskError(f"{len(self.failures)} of {len(self.items)} prompts failed: {broken}")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "items": [item.as_dict() for item in self.items],
            "concurrency": self.concurrency,
            "peak_concurrency": self.peak_concurrency,
            "duration_s": round(self.duration_s, 6),
            "ok": self.ok,
            "ok_count": len(self.successes),
            "failed_count": len(self.failures),
        }


class _Meter:
    """Thread-safe in-flight counter; the source of ``peak_concurrency``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live = 0
        self.peak = 0

    def __enter__(self) -> "_Meter":
        with self._lock:
            self._live += 1
            if self._live > self.peak:
                self.peak = self._live
        return self

    def __exit__(self, *exc_info: Any) -> None:
        with self._lock:
            self._live -= 1

    @property
    def live(self) -> int:
        with self._lock:
            return self._live


def _coerce_runtime(runtime: Any) -> Any:
    """Accept a runtime object, a bare handler, or nothing (offline default)."""
    if runtime is None:
        return AskRuntime()
    if hasattr(runtime, "ask"):
        return runtime
    if callable(runtime):
        return AskRuntime(handler=runtime)
    raise BatchAskError(
        "runtime must be an object with .ask(prompt, **options) or a "
        f"callable handler, got {type(runtime).__name__}"
    )


def _validate(prompts: Sequence[str], concurrency: int) -> None:
    if not isinstance(concurrency, int) or isinstance(concurrency, bool):
        raise BatchAskError(f"concurrency must be an int, got {type(concurrency).__name__}")
    if concurrency < 1:
        raise BatchAskError(f"concurrency must be at least 1, got {concurrency}")
    for position, prompt in enumerate(prompts):
        if not isinstance(prompt, str):
            raise BatchAskError(f"prompt {position} is {type(prompt).__name__}, expected str")
        if not prompt.strip():
            raise BatchAskError(f"prompt {position} is empty")


def _ask_once(runtime: Any, prompt: str, options: Dict[str, Any]) -> Tuple[bool, str, str, str, Optional[str]]:
    """One attempt: returns ``(ok, text, model, error, model_name)``."""
    try:
        response = runtime.ask(prompt, **options)
    except Exception as exc:  # a provider must not take the batch down
        return False, "", "", f"{type(exc).__name__}: {exc}", ""
    if isinstance(response, AskResponse):
        return response.ok, response.text, response.model, response.error, response.model
    if isinstance(response, str):
        return True, response, "", None, ""
    if response is None:
        return False, "", "", "provider returned None", ""
    ok = bool(getattr(response, "ok", False))
    text = str(getattr(response, "text", "") or "")
    error = getattr(response, "error", None)
    model = str(getattr(response, "model", "") or "")
    if ok and not error:
        return True, text, model, None, model
    return False, text, model, str(error or "provider reported failure"), model


def _run_item(
    index: int,
    prompt: str,
    runtime: Any,
    options: Dict[str, Any],
    retries: int,
) -> BatchItem:
    started = time.perf_counter()
    attempts = 0
    last = (False, "", "", "not attempted", "")
    while attempts <= retries:
        attempts += 1
        last = _ask_once(runtime, prompt, options)
        if last[0]:
            break
    ok, text, model, error, _ = last
    return BatchItem(
        index=index,
        prompt=prompt,
        ok=ok,
        text=text,
        error=None if ok else error,
        model=model,
        attempts=attempts,
        duration_s=time.perf_counter() - started,
    )


def ask_batch(
    prompts: Sequence[str],
    concurrency: int = DEFAULT_CONCURRENCY,
    *,
    runtime: Any = None,
    retries: int = 0,
    fail_fast: bool = False,
    **options: Any,
) -> BatchResult:
    """Ask every prompt in ``prompts`` in parallel, at most ``concurrency`` at once.

    Parameters
    ----------
    prompts:
        Prompts to send. Order is preserved in the result; duplicates are run
        separately (dedupe upstream if you want shared answers).
    concurrency:
        Maximum calls in flight at any moment (>= 1, default 4).
    runtime:
        :class:`~whisper_lang.ai.ask_runtime.AskRuntime`, any object exposing
        ``ask(prompt, **options)``, or a plain ``handler(prompt, options)``
        callable. ``None`` uses the default runtime, which fails each item with
        "No AI provider configured" when nothing is wired up.
    retries:
        Extra attempts for a failed prompt (``0`` means ask once).
    fail_fast:
        Stop starting new prompts after the first failure; pending prompts are
        cancelled and reported with :data:`CANCELLED`.
    **options:
        Forwarded to ``runtime.ask`` for every prompt (e.g. ``temperature=0``).
    """
    if retries < 0:
        raise BatchAskError(f"retries must be >= 0, got {retries}")
    if isinstance(prompts, (str, bytes)):
        raise BatchAskError("prompts must be a sequence of prompts, not a single string")
    prompt_list: List[str] = list(prompts)
    _validate(prompt_list, concurrency)
    engine = _coerce_runtime(runtime)

    started = time.perf_counter()
    results: List[Optional[BatchItem]] = [None] * len(prompt_list)
    meter = _Meter()
    stop = threading.Event()

    def work(index: int, prompt: str) -> BatchItem:
        with meter:
            return _run_item(index, prompt, engine, dict(options), retries)

    if prompt_list:
        workers = min(concurrency, len(prompt_list))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="whisper-batch") as pool:
            pending: Dict[Future, int] = {}
            next_index = 0
            while next_index < len(prompt_list):
                if stop.is_set():
                    break
                if len(pending) >= workers:
                    done, _ = wait(tuple(pending), timeout=0.05, return_when=FIRST_COMPLETED)
                    for future in done:
                        index = pending.pop(future)
                        results[index] = future.result()
                        if fail_fast and not results[index].ok:
                            stop.set()
                    continue
                pending[pool.submit(work, next_index, prompt_list[next_index])] = next_index
                next_index += 1

            # Drain whatever is still running (and honour `stop` promptly).
            while pending:
                done, _ = wait(tuple(pending), timeout=0.05, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    results[index] = future.result()
                    if fail_fast and not results[index].ok:
                        stop.set()

    # Anything never started because of fail_fast is reported, not dropped.
    for index, item in enumerate(results):
        if item is None:
            results[index] = BatchItem(
                index=index,
                prompt=prompt_list[index],
                ok=False,
                error=CANCELLED,
            )

    return BatchResult(
        items=tuple(results),  # type: ignore[arg-type]
        concurrency=concurrency,
        duration_s=time.perf_counter() - started,
        peak_concurrency=meter.peak,
    )


def _slow_handler(prompt: str, options: Optional[Dict[str, Any]] = None) -> str:
    """Local demo provider: sleeps, then echoes the prompt back upper-cased."""
    delay = float((options or {}).get("delay", 0.02))
    time.sleep(delay)
    return prompt.upper()


def main() -> int:
    """Run a real batch against a local provider and verify the contract."""
    prompts = [f"prompt {n}" for n in range(8)]
    result = ask_batch(prompts, concurrency=4, runtime=_slow_handler, delay=0.05)

    assert result.ok, f"batch failed: {[i.error for i in result.failures]}"
    assert [item.text for item in result.items] == [p.upper() for p in prompts]
    assert result.peak_concurrency == 4, result.peak_concurrency
    # 8 prompts with 50ms of work in 4 lanes cannot finish in a single lane's time.
    assert result.duration_s < 8 * 0.05, result.duration_s

    failed = ask_batch(["fine", "boom"], concurrency=2,
                       runtime=lambda p, o: (_ for _ in ()).throw(RuntimeError("offline"))
                       if p == "boom" else "ok")
    assert len(failed.failures) == 1 and failed.items[0].ok
    print(f"results={len(result)} peak={result.peak_concurrency} "
          f"duration={result.duration_s:.3f}s failures_isolated={len(failed.failures)}")
    print("WHISP-353 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
