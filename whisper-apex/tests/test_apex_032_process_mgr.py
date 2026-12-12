"""Tests for APEX-032 Child process manager."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.tools.process_mgr import ProcessManager


def test_start_stream_and_terminate_tree() -> None:
    mgr = ProcessManager()
    mp = mgr.start([sys.executable, "-c", "import time; print('hello', flush=True); time.sleep(30)"])
    try:
        line = next(mgr.stream_output(mp.pid))
        assert line == "hello"
        assert mp.is_running()
    finally:
        mgr.terminate_tree(mp.pid)
    assert not mp.is_running()
