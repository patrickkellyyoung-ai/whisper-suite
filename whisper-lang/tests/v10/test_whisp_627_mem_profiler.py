"""Real temporary/retained allocations, tracer ownership, Whisper frames and CLI."""
import json
import subprocess
import sys
import threading
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from whisper_lang.tools.mem_profiler import MemoryProfilerError, profile_callable, profile_file


def test_actual_temporary_peak_and_retained_allocations_are_distinct():
    def allocate():
        temporary = bytearray(4 * 1024 * 1024)
        temporary[0] = 17
        del temporary
        return bytearray(1024 * 1024)

    run = profile_callable(allocate, top=5)
    assert len(run.value) == 1024 * 1024
    assert run.report.peak_bytes >= 4 * 1024 * 1024
    assert run.report.current_bytes >= 1024 * 1024
    assert run.report.current_bytes < run.report.peak_bytes
    assert run.report.positive_growth_bytes >= 1024 * 1024
    assert any(Path(item.filename) == Path(__file__) and item.bytes_change >= 1024 * 1024
               for item in run.report.allocations)
    assert not tracemalloc.is_tracing()


def test_original_program_error_propagates_and_tracer_is_cleaned():
    original = ValueError("actual allocation failure")

    def fail():
        buffer = bytearray(4096)
        buffer[0] = 1
        raise original

    with pytest.raises(ValueError) as caught:
        profile_callable(fail)
    assert caught.value is original and not tracemalloc.is_tracing()
    assert len(profile_callable(lambda: bytearray(1024)).value) == 1024


def test_existing_tracer_and_invalid_settings_preserve_ownership():
    called = []
    tracemalloc.start()
    try:
        with pytest.raises(MemoryProfilerError) as caught:
            profile_callable(lambda: called.append("ran"))
        assert caught.value.code == "TRACE_ACTIVE" and tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()
    for options in ({"top": True}, {"top": 0}, {"frames": 26}):
        with pytest.raises(MemoryProfilerError):
            profile_callable(lambda: called.append("ran"), **options)
    assert called == [] and not tracemalloc.is_tracing()


def test_concurrent_profile_is_refused_without_stopping_active_session():
    started, release = threading.Event(), threading.Event()

    def allocate():
        started.set()
        assert release.wait(timeout=5)
        return bytearray(8192)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(profile_callable, allocate)
        try:
            assert started.wait(timeout=5)
            with pytest.raises(MemoryProfilerError) as caught:
                profile_callable(lambda: bytearray(128))
            assert caught.value.code == "BUSY" and tracemalloc.is_tracing()
        finally:
            release.set()
        assert len(future.result(timeout=5).value) == 8192
    assert not tracemalloc.is_tracing()


def test_actual_whisper_allocation_frames_and_real_cli_report(tmp_path):
    source = tmp_path / "allocation.wh"
    source.write_text("fn main():\n    let data = bytearray(1048576)\n    print(len(data))\n    return data\n",
                      encoding="utf-8")
    report = profile_file(source, top=5)
    assert report.peak_bytes >= 1048576 and report.return_type == "bytearray"
    assert report.printed_lines == ("1048576",)
    assert any(Path(item.filename) == source and item.bytes_change >= 1048576 for item in report.allocations)
    assert "not RSS" in report.to_text()
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", "profile", "--mem", str(source),
                             "--json", "--top", "3"], cwd=root, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["peak_bytes"] >= 1048576 and data["printed_lines"] == ["1048576"]
    assert len(data["allocations"]) <= 3 and data["return_type"] == "bytearray"


def test_failing_whisper_cli_is_not_a_success_report(tmp_path):
    source = tmp_path / "broken.wh"
    source.write_text("fn main():\n    return 1 / 0\n", encoding="utf-8")
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", "profile", "--mem", str(source),
                             "--json"], cwd=root, capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and "EXECUTION_FAILED" in result.stderr
    assert not result.stdout.strip()
    with pytest.raises(MemoryProfilerError):
        profile_file(tmp_path / "missing.wh")


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_627_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
