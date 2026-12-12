"""APEX-044: Test controlled desktop input adapter in dry-run mode."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.tools.desktop_input import DesktopInputAdapter, InputDeniedError


def test_desktop_input_dry_run_and_bounds() -> None:
    # Denied without approval
    unapproved = DesktopInputAdapter(dry_run=True, approval_cb=None)
    try:
        unapproved.click(100, 100)
        raise AssertionError("Expected InputDeniedError")
    except InputDeniedError:
        pass

    # Approved workflow in dry-run mode
    adapter = DesktopInputAdapter(
        screen_width=1920,
        screen_height=1080,
        dry_run=True,
        approval_cb=lambda desc: True,
    )
    ev1 = adapter.move_pointer(200, 300)
    ev2 = adapter.click(200, 300)
    ev3 = adapter.type_text("hello apex")
    assert len(adapter.history) == 3
    assert ev1.dry_run and ev2.kind == "click" and ev3.text == "hello apex"

    # Out-of-bounds rejected
    try:
        adapter.click(5000, 100)
        raise AssertionError("Expected ValueError for out-of-bounds coordinates")
    except ValueError:
        pass


if __name__ == "__main__":
    test_desktop_input_dry_run_and_bounds()
    print("APEX-044 PASS: DesktopInputAdapter authorized dry-run & bounds checks verified.")
