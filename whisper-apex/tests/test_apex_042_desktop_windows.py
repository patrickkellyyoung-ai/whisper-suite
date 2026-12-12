"""APEX-042: acceptance test for window discovery adapter.

Acceptance test: pytest tests/test_apex_042_desktop_windows.py lists real
windows with stable IDs.
"""

import os

import pytest

from apex.tools.desktop_windows import (
    WindowInfo,
    enumerate_windows,
    get_window_by_id,
    window_bounds,
    window_pid,
)


def test_enumerate_windows_returns_list():
    windows = enumerate_windows()
    assert isinstance(windows, list)


def test_enumerate_windows_have_required_fields():
    windows = enumerate_windows()
    for w in windows:
        assert isinstance(w, WindowInfo)
        assert isinstance(w.hwnd, int)
        assert w.hwnd != 0
        assert isinstance(w.title, str)
        assert len(w.bounds) == 4
        assert isinstance(w.pid, int)


def test_enumerate_windows_have_non_empty_titles():
    windows = enumerate_windows()
    for w in windows:
        assert w.title.strip() != ""


def test_window_ids_are_stable():
    """HWNDs should be stable across two enumerations."""
    w1 = enumerate_windows()
    w2 = enumerate_windows()
    ids1 = {w.hwnd for w in w1}
    ids2 = {w.hwnd for w in w2}
    # At least the intersection should be non-empty if any windows exist
    if w1:
        assert len(ids1 & ids2) > 0


def test_get_window_by_id():
    windows = enumerate_windows()
    if not windows:
        pytest.skip("no visible windows on this desktop")
    target = windows[0]
    found = get_window_by_id(target.hwnd)
    assert found is not None
    assert found.hwnd == target.hwnd
    assert found.title == target.title


def test_window_bounds_and_pid():
    windows = enumerate_windows()
    if not windows:
        pytest.skip("no visible windows on this desktop")
    target = windows[0]
    bounds = window_bounds(target.hwnd)
    assert bounds is not None
    assert len(bounds) == 4
    pid = window_pid(target.hwnd)
    assert pid is not None
    assert pid == target.pid
    assert pid > 0


def test_get_unknown_window_returns_none():
    assert get_window_by_id(999999999) is None
    assert window_bounds(999999999) is None
    assert window_pid(999999999) is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
