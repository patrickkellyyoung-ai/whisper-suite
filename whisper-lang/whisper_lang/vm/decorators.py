"""WHISP-216: Built-in decorators (@cache, @retry, @timeit, @deprecated)."""

from __future__ import annotations

import functools
import time
import warnings
from typing import Any, Callable, Dict, Tuple, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


def cache(fn: F) -> F:
    """Memoize function calls by positional/keyword arguments."""
    memo: Dict[Tuple[Any, ...], Any] = {}

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        key = (args, tuple(sorted(kwargs.items())))
        if key not in memo:
            memo[key] = fn(*args, **kwargs)
        return memo[key]

    wrapper.cache_clear = memo.clear  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]


def retry(max_attempts: int = 3, delay_s: float = 0.0) -> Callable[[F], F]:
    """Retry a failing function up to max_attempts times."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    def decorator(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc: Exception | None = None
            for attempt in range(max_attempts):
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    if attempt + 1 < max_attempts and delay_s > 0:
                        time.sleep(delay_s)
            assert last_exc is not None
            raise last_exc

        return wrapper  # type: ignore[return-value]

    return decorator


def timeit(fn: F) -> F:
    """Record last execution duration in seconds on wrapper.last_elapsed_s."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            wrapper.last_elapsed_s = time.perf_counter() - start  # type: ignore[attr-defined]

    wrapper.last_elapsed_s = 0.0  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]


def deprecated(reason: str = "") -> Callable[[F], F]:
    """Emit a DeprecationWarning when the decorated function is called."""

    def decorator(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            msg = f"{fn.__name__} is deprecated" + (f": {reason}" if reason else "")
            warnings.warn(msg, DeprecationWarning, stacklevel=2)
            return fn(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator
