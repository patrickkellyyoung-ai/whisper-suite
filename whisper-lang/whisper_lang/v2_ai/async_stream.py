"""Pull-based runtime for typed Whisper stream values and for-await loops."""
from __future__ import annotations

import sys
from contextlib import aclosing
from pathlib import Path
from typing import AsyncGenerator, Awaitable, Callable, Generic, Mapping, TypeVar

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.unified_parser import Block, For, Name

T = TypeVar("T")


class AsyncStream(Generic[T]):
    """Single-consumer stream that requests a value only when the consumer reads."""

    def __init__(self, source: AsyncGenerator[T, None], element_type: type[T]) -> None:
        self._source = source
        self._element_type = element_type

    def __aiter__(self) -> AsyncStream[T]:
        return self

    async def __anext__(self) -> T:
        value = await anext(self._source)
        if type(value) is not self._element_type:
            raise TypeError(f"stream expects {self._element_type.__name__}, got {type(value).__name__}")
        return value

    async def aclose(self) -> None:
        await self._source.aclose()


def stream_element_type(annotation: str) -> str:
    """Extract the element annotation from a canonical parsed stream type."""
    if not annotation.startswith("stream<") or not annotation.endswith(">") or len(annotation) <= 8:
        raise ValueError(f"Expected stream<T>, got {annotation!r}")
    return annotation[7:-1]


async def run_for_await(
    loop: For,
    streams: Mapping[str, AsyncStream[T]],
    execute_body: Callable[[Block, str, T], Awaitable[bool]],
) -> None:
    """Execute a named stream loop with a host body evaluator; False breaks."""
    if not loop.is_async or not isinstance(loop.iterable, Name) or loop.body is None:
        raise ValueError("Expected a for-await loop over a named stream")
    stream_name = loop.iterable.ident
    if stream_name not in streams:
        raise ValueError(f"No async stream bound to {stream_name!r}")
    async with aclosing(streams[stream_name]) as stream:
        async for value in stream:
            if not await execute_body(loop.body, loop.var, value):
                break


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_013_async_stream.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-013-R2 ASYNC STREAM PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
