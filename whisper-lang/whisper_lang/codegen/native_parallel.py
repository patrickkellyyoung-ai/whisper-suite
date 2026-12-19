"""Native lowering for Whisper's chunked ``parallel for`` range loops."""
from __future__ import annotations

import re


class NativeParallelError(ValueError):
    """The parallel-loop header cannot be represented safely in Rust."""


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def parallel_loop_header(variable: str, start: str, end: str, *, chunk_size: int = 128) -> list[str]:
    """Return Rust lines opening a scoped, work-stealing range loop.

    Work is divided into fixed-size chunks claimed through ``AtomicUsize``.
    Every spawned worker is joined by ``std::thread::scope`` before the loop
    returns. Captured loop-body values are borrowed, so Rust rejects unsafe
    unsynchronised mutation while atomics and mutexes remain usable.
    """
    if not _IDENT.fullmatch(variable):
        raise NativeParallelError(f"invalid parallel loop variable: {variable!r}")
    if not isinstance(start, str) or not start.strip() or not isinstance(end, str) or not end.strip():
        raise NativeParallelError("parallel range start and end expressions are required")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise NativeParallelError("parallel chunk_size must be a positive integer")
    return [
        "{",
        f"    let __wh_parallel_start: i64 = ({start}) as i64;",
        f"    let __wh_parallel_end: i64 = ({end}) as i64;",
        f"    let __wh_parallel_chunk: i64 = {chunk_size};",
        "    let __wh_parallel_chunk_count: usize = if __wh_parallel_end <= __wh_parallel_start {",
        "        0",
        "    } else {",
        "        (((__wh_parallel_end as i128 - __wh_parallel_start as i128 - 1) / __wh_parallel_chunk as i128) + 1) as usize",
        "    };",
        "    let __wh_parallel_next = std::sync::atomic::AtomicUsize::new(0);",
        "    let __wh_parallel_workers = std::thread::available_parallelism()",
        "        .map(|n| n.get()).unwrap_or(1).min(__wh_parallel_chunk_count.max(1));",
        "    std::thread::scope(|scope| {",
        "        for _worker in 0..__wh_parallel_workers {",
        "            scope.spawn(|| {",
        "                loop {",
        "                    let __wh_parallel_index = __wh_parallel_next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);",
        "                    if __wh_parallel_index >= __wh_parallel_chunk_count { break; }",
        "                    let __wh_parallel_lo = (__wh_parallel_start as i128 + __wh_parallel_index as i128 * __wh_parallel_chunk as i128) as i64;",
        "                    let __wh_parallel_hi = (__wh_parallel_lo as i128 + __wh_parallel_chunk as i128).min(__wh_parallel_end as i128) as i64;",
        f"                    for {variable} in __wh_parallel_lo..__wh_parallel_hi {{",
    ]


def parallel_loop_closers() -> tuple[str, ...]:
    """Close tokens in inner-to-outer order for :func:`parallel_loop_header`."""
    return ("}", "}", "});", "}", "});", "}")


def main() -> int:
    lines = parallel_loop_header("i", "0", "1000", chunk_size=32)
    assert any("std::thread::scope" in line for line in lines)
    assert any("AtomicUsize" in line for line in lines)
    print("WHISP-244 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
