"""WHISP-579 acceptance: std.daemon background service runner."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.daemon import (  # noqa: E402
    DaemonError, start, status, stop,
)


@pytest.fixture()
def daemon_dir(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("WHISPER_DAEMON_DIR", str(tmp_path))
    return tmp_path


def _sleep_script(marker: Path) -> str:
    return (
        "import time, pathlib\n"
        f"pathlib.Path({str(marker)!r}).write_text('up')\n"
        "time.sleep(30)\n"
    )


def test_start_runs_background_and_records_pid(daemon_dir, tmp_path: Path) -> None:
    marker = tmp_path / "m1.txt"
    st = start("svc1", [sys.executable, "-c", _sleep_script(marker)])
    try:
        assert st.running and st.pid > 0
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not marker.is_file():
            time.sleep(0.05)
        assert marker.is_file(), "daemon child did not start"
        state_file = daemon_dir / "svc1.pid"
        assert state_file.is_file()
        assert int(state_file.read_text(encoding="utf-8").strip()) == st.pid
    finally:
        stop("svc1")


def test_status_reports_running(daemon_dir, tmp_path: Path) -> None:
    marker = tmp_path / "m2.txt"
    st = start("svc2", [sys.executable, "-c", _sleep_script(marker)])
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not marker.is_file():
            time.sleep(0.05)
        st2 = status("svc2")
        assert st2.running and st2.pid == st.pid
    finally:
        stop("svc2")


def test_stop_terminates_and_clears_state(daemon_dir, tmp_path: Path) -> None:
    marker = tmp_path / "m3.txt"
    st = start("svc3", [sys.executable, "-c", _sleep_script(marker)])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not marker.is_file():
        time.sleep(0.05)
    stopped = stop("svc3")
    assert not stopped.running
    assert not (daemon_dir / "svc3.pid").is_file()
    assert not status("svc3").running


def test_status_not_running_when_never_started(daemon_dir) -> None:
    st = status("ghost")
    assert not st.running and st.pid == 0


def test_start_duplicate_running_raises(daemon_dir, tmp_path: Path) -> None:
    marker = tmp_path / "m4.txt"
    st = start("svc4", [sys.executable, "-c", _sleep_script(marker)])
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not marker.is_file():
            time.sleep(0.05)
        with pytest.raises(DaemonError, match="already running"):
            start("svc4", [sys.executable, "-c", _sleep_script(marker)])
    finally:
        stop("svc4")


def test_start_empty_command_raises(daemon_dir) -> None:
    with pytest.raises(DaemonError, match="non-empty"):
        start("svc5", [])


def test_invalid_name_raises(daemon_dir) -> None:
    with pytest.raises(DaemonError):
        start("bad name!", [sys.executable, "-c", "pass"])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    os.environ["WHISPER_DAEMON_DIR"] = str(tmp)
    for t in tests:
        try:
            t(tmp, tmp)
        except TypeError:
            try:
                t(tmp)
            except TypeError:
                t()
        print(f"  ok {t.__name__}")
    print("WHISP-579 PASS: std.daemon background service runner verified")
    print("WHISP579_DAEMON_OK")
