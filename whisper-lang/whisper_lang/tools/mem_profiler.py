"""Owned tracemalloc sessions for real Whisper execution and allocation reports."""
from __future__ import annotations

import json
import sys
import threading
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Generic, TypeVar

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.pop(0)
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.full_runtime import WhisperRuntimeError, run_whisper_program

__all__ = ["MemoryProfilerError", "Allocation", "MemoryReport", "ProfiledRun",
           "profile_callable", "profile_file"]
_LOCK = threading.Lock()
_T = TypeVar("_T")


class MemoryProfilerError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class Allocation:
    filename: str
    line: int
    bytes_change: int
    blocks_change: int


@dataclass(frozen=True)
class MemoryReport:
    baseline_bytes: int
    current_bytes: int
    peak_bytes: int
    net_bytes: int
    positive_growth_bytes: int
    elapsed_s: float
    allocations: tuple[Allocation, ...]
    source: str | None = None
    return_type: str = ""
    printed_lines: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)

    def to_text(self) -> str:
        lines = ["Python traced allocations (not RSS, native/GPU memory or a hard limit)",
                 f"peak={self.peak_bytes} bytes current={self.current_bytes} bytes net={self.net_bytes} bytes",
                 f"elapsed={self.elapsed_s:.6f}s positive_growth={self.positive_growth_bytes} bytes"]
        for allocation in self.allocations:
            lines.append(f"{allocation.filename}:{allocation.line} "
                         f"+{allocation.bytes_change} bytes ({allocation.blocks_change:+d} blocks)")
        if self.printed_lines:
            lines.extend(["Program output:", *self.printed_lines])
        return "\n".join(lines)


@dataclass(frozen=True)
class ProfiledRun(Generic[_T]):
    value: _T
    report: MemoryReport


def profile_callable(function: Callable[[], _T], *, top: int = 20, frames: int = 10) -> ProfiledRun[_T]:
    """Measure one callable, retaining its real result until the final snapshot.

    Peak captures temporary allocations; line rows show positive retained growth.
    Tracing covers Python allocations process-wide, including concurrent threads,
    not native allocations, RSS or GPU memory. Existing tracers are refused, never
    reset/stopped. Our sessions do not overlap; external mutation during a session
    is not coordinated. Program exceptions propagate after tracer cleanup.
    """
    if not callable(function):
        raise MemoryProfilerError("INVALID_INPUT", "function must be callable")
    if type(top) is not int or not 1 <= top <= 1000:
        raise MemoryProfilerError("INVALID_INPUT", "top must be from 1 to 1000")
    if type(frames) is not int or not 1 <= frames <= 25:
        raise MemoryProfilerError("INVALID_INPUT", "frames must be from 1 to 25")
    if not _LOCK.acquire(blocking=False):
        raise MemoryProfilerError("BUSY", "another allocation profile is running")
    try:
        if tracemalloc.is_tracing():
            raise MemoryProfilerError("TRACE_ACTIVE", "an existing tracer belongs to another caller")
        tracemalloc.start(frames)
        try:
            before = tracemalloc.take_snapshot()
            baseline, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            started = time.perf_counter()
            value = function()
            elapsed = time.perf_counter() - started
            current, peak = tracemalloc.get_traced_memory()
            after = tracemalloc.take_snapshot()
            growth = sorted((stat for stat in after.compare_to(before, "lineno") if stat.size_diff > 0),
                            key=lambda stat: (-stat.size_diff, str(stat.traceback)))
            allocations = tuple(Allocation(stat.traceback[0].filename, stat.traceback[0].lineno,
                                           stat.size_diff, stat.count_diff) for stat in growth[:top])
            report = MemoryReport(baseline, current, peak, current - baseline,
                                  sum(stat.size_diff for stat in growth), elapsed, allocations,
                                  return_type=type(value).__name__)
        finally:
            tracemalloc.stop()
        return ProfiledRun(value, report)
    finally:
        _LOCK.release()


def profile_file(path: Path | str, *, top: int = 20, frames: int = 10) -> MemoryReport:
    """Execute the real full-language runtime, including main, and capture its prints.

    Input reading/importing this profiler precedes measurement. Parsing/compiling
    inside the runtime is included. Allocation lines refer to compiled Python
    frames labelled with .wh filenames; expanded syntax can shift physical lines.
    This executes the application normally; it is not a sandbox.
    """
    source_path = Path(path).resolve()
    if not source_path.is_file() or source_path.suffix.lower() != ".wh":
        raise MemoryProfilerError("INVALID_SOURCE", "path must name an existing .wh program")
    try:
        source = source_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise MemoryProfilerError("READ_FAILED", str(error)) from error
    try:
        run = profile_callable(lambda: run_whisper_program(
            source, source_path=source_path, call_main=True, capture_stdout=True), top=top, frames=frames)
    except (WhisperRuntimeError, SyntaxError) as error:
        raise MemoryProfilerError("EXECUTION_FAILED", str(error)) from error
    value, printed, _environment = run.value
    return replace(run.report, source=str(source_path), return_type=type(value).__name__,
                   printed_lines=tuple(printed))


def main() -> int:
    import pytest

    result = pytest.main([str(ROOT / "tests" / "v10" / "test_whisp_627_mem_profiler.py"), "-q"])
    if result == 0:
        print("WHISP_627_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
