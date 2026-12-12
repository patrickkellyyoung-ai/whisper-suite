"""APEX-042: Window discovery adapter (Win32 ctypes).

Enumerates visible permitted application windows via Win32 ctypes:
title, HWND/id, bounds, PID.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
from typing import Any

user32 = ctypes.windll.user32
user32.IsWindowVisible.argtypes = [wt.HWND]
user32.IsWindowVisible.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.GetWindowRect.restype = ctypes.c_int
user32.GetWindowThreadProcessId.argtypes = [wt.HWND]
user32.GetWindowThreadProcessId.restype = ctypes.c_ulong
user32.EnumWindows.argtypes = [ctypes.CFUNCTYPE(ctypes.c_int, wt.HWND)]
user32.EnumWindows.restype = ctypes.c_int

user32.GetWindowTextLengthW.argtypes = [wt.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int


class WindowInfo:
    """A visible, permitted application window."""

    def __init__(self, hwnd: int, title: str, bounds: tuple[int, int, int, int], pid: int):
        self.hwnd = hwnd
        self.title = title
        self.bounds = bounds  # (left, top, right, bottom)
        self.pid = pid

    def __repr__(self) -> str:
        return f"WindowInfo(hwnd={self.hwnd}, title={self.title!r}, pid={self.pid})"


def _window_title(hwnd: int) -> str:
    length = kernel32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    kernel32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value or ""


def _window_rect(hwnd: int) -> tuple[int, int, int, int]:
    rect = wt.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return (0, 0, 0, 0)
    return (rect.left, rect.top, rect.right, rect.bottom)


def _window_pid(hwnd: int) -> int:
    return user32.GetWindowThreadProcessId(hwnd)


EnumWindowsProc = ctypes.CFUNCTYPE(ctypes.c_int, wt.HWND)


def enumerate_windows() -> list[WindowInfo]:
    """Enumerate visible windows with non-empty titles."""
    results: list[WindowInfo] = []
    seen: set[int] = set()

    def callback(hwnd: int) -> int:
        if hwnd in seen:
            return 1
        seen.add(hwnd)
        try:
            if not user32.IsWindowVisible(hwnd):
                return 1
            title = _window_title(hwnd)
            if not title:
                return 1
            pid = _window_pid(hwnd)
            bounds = _window_rect(hwnd)
            results.append(WindowInfo(hwnd, title, bounds, pid))
        except Exception:
            pass
        return 1

    callback_ref = EnumWindowsProc(callback)
    user32.EnumWindows(callback_ref)
    return results


def get_window_by_id(hwnd: int) -> WindowInfo | None:
    for w in enumerate_windows():
        if w.hwnd == hwnd:
            return w
    return None


def window_bounds(hwnd: int) -> tuple[int, int, int, int] | None:
    for w in enumerate_windows():
        if w.hwnd == hwnd:
            return w.bounds
    return None


def window_pid(hwnd: int) -> int | None:
    for w in enumerate_windows():
        if w.hwnd == hwnd:
            return w.pid
    return None


__all__ = ["WindowInfo", "enumerate_windows", "get_window_by_id", "window_bounds", "window_pid"]
