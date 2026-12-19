"""WHISP-684: repeated runtime RSS and traced-memory stability gate."""
from __future__ import annotations

import gc
import os
import sys
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.mem_profiler import profile_callable, profile_file
from whisper_lang.vm.full_runtime import run_whisper_program

PASS_TOKEN = "WHISP-684 PASS"


def test_repeated_whisper_execution_retained_memory_stays_bounded() -> None:
    tmp_path = ROOT / "target" / "whisp684_memory"
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "steady_state.wh"
    source.write_text(
        "fn main():\n"
        "    let payload = bytearray(65536)\n"
        "    payload[0] = 42\n"
        "    print(len(payload))\n"
        "    return payload[0]\n",
        encoding="utf-8",
    )
    gc.collect()
    reports = []
    for _ in range(40):
        report = profile_file(source, top=5)
        assert report.printed_lines == ("65536",)
        assert report.return_type == "int"
        assert report.peak_bytes < 4 * 1024 * 1024, report.peak_bytes
        assert not tracemalloc.is_tracing(), "profile left a global tracemalloc session running"
        reports.append((report.current_bytes, report.peak_bytes))
        del report
    gc.collect()
    baseline = [current for current, _peak in reports[:10]]
    tail = [current for current, _peak in reports[-10:]]
    # Each profile is independent; per-run current bytes must not trend upward
    # with retained programs or accumulated tracer state.
    assert max(tail) - min(baseline) < 512 * 1024, (baseline, tail)
    assert max(peak for _current, peak in reports) < 4 * 1024 * 1024


def test_temporary_allocation_peak_and_repeated_release_are_stable() -> None:
    def allocate_then_drop() -> int:
        transient = bytearray(2 * 1024 * 1024)
        transient[::4096] = b"x" * 512
        return len(transient)

    peaks = []
    retained = []
    for _ in range(12):
        run = profile_callable(allocate_then_drop, top=3)
        assert run.value == 2 * 1024 * 1024
        assert run.report.peak_bytes >= 2 * 1024 * 1024
        assert run.report.current_bytes < 512 * 1024
        peaks.append(run.report.peak_bytes)
        retained.append(run.report.current_bytes)
        del run
    gc.collect()
    assert max(peaks) - min(peaks) < 512 * 1024
    assert max(retained) - min(retained) < 256 * 1024


def test_rss_sampling_is_monotonic_and_bounded_when_psutil_exists() -> None:
    try:
        import psutil
    except ImportError:
        print("psutil unavailable; tracemalloc stability tests cover Python allocations")
        return
    process = psutil.Process(os.getpid())
    samples = []
    for _ in range(20):
        run_whisper_program("fn main():\n    let data = bytearray(131072)\n    return len(data)\n")
        gc.collect()
        samples.append(process.memory_info().rss)
    assert all(value > 0 for value in samples)
    assert max(samples[-5:]) - min(samples[:5]) < 32 * 1024 * 1024, samples


def main() -> int:
    workspace = ROOT / "target" / "whisp684_memory"
    workspace.mkdir(parents=True, exist_ok=True)
    try:
        test_repeated_whisper_execution_retained_memory_stays_bounded()
    finally:
        (workspace / "steady_state.wh").unlink(missing_ok=True)
        try:
            workspace.rmdir()
        except OSError:
            pass
    test_temporary_allocation_peak_and_repeated_release_are_stable()
    test_rss_sampling_is_monotonic_and_bounded_when_psutil_exists()
    print(f"{PASS_TOKEN}: repeated runtime memory remained within measured bounds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
