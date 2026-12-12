"""Allow-listed window-only PNG capture, without desktop-wide screenshots."""
from __future__ import annotations

import ctypes
import io
import os
import sys
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.contracts import ApexError
from apex.tools.fs_write import write_file


class CaptureError(ApexError):
    def __init__(self, code: str, message: str):
        super().__init__(code, message)


@dataclass(frozen=True)
class WindowSurface:
    hwnd: int
    pid: int
    bounds: tuple[int, int, int, int]


@dataclass(frozen=True)
class CaptureArtifact:
    path: str
    hwnd: int
    pid: int
    bounds: tuple[int, int, int, int]
    sha256: str
    size: int


class CaptureBackend(Protocol):
    def describe(self, hwnd: int) -> WindowSurface: ...
    def render(self, surface: WindowSurface) -> bytes: ...


class _BitmapHeader(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class Win32CaptureBackend:
    """Requires application PrintWindow support; never falls back to screen capture."""

    def __init__(self):
        if os.name != "nt":
            raise CaptureError("UNSUPPORTED_PLATFORM", "Win32 capture requires Windows")
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.gdi = ctypes.WinDLL("gdi32", use_last_error=True)
        signatures = [
            (self.user, "IsWindow", [wintypes.HWND], wintypes.BOOL),
            (self.user, "IsWindowVisible", [wintypes.HWND], wintypes.BOOL),
            (self.user, "IsIconic", [wintypes.HWND], wintypes.BOOL),
            (self.user, "GetWindowThreadProcessId", [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
            (self.user, "GetWindowRect", [wintypes.HWND, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
            (self.user, "GetDC", [wintypes.HWND], wintypes.HDC),
            (self.user, "ReleaseDC", [wintypes.HWND, wintypes.HDC], ctypes.c_int),
            (self.user, "PrintWindow", [wintypes.HWND, wintypes.HDC, wintypes.UINT], wintypes.BOOL),
            (self.gdi, "CreateCompatibleDC", [wintypes.HDC], wintypes.HDC),
            (self.gdi, "CreateCompatibleBitmap", [wintypes.HDC, ctypes.c_int, ctypes.c_int], wintypes.HBITMAP),
            (self.gdi, "SelectObject", [wintypes.HDC, wintypes.HANDLE], wintypes.HANDLE),
            (self.gdi, "DeleteObject", [wintypes.HANDLE], wintypes.BOOL),
            (self.gdi, "DeleteDC", [wintypes.HDC], wintypes.BOOL),
            (self.gdi, "GetDIBits", [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
                                  ctypes.c_void_p, ctypes.POINTER(_BitmapHeader), wintypes.UINT], ctypes.c_int),
        ]
        for library, name, arguments, result in signatures:
            function = getattr(library, name)
            function.argtypes, function.restype = arguments, result

    def describe(self, hwnd: int) -> WindowSurface:
        if not self.user.IsWindow(hwnd):
            raise CaptureError("INVALID_WINDOW", "window no longer exists")
        if not self.user.IsWindowVisible(hwnd) or self.user.IsIconic(hwnd):
            raise CaptureError("WINDOW_UNAVAILABLE", "window is hidden or minimized")
        pid, rect = wintypes.DWORD(), wintypes.RECT()
        if not self.user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)):
            raise CaptureError("WINDOW_QUERY_FAILED", "cannot identify window process")
        if not self.user.GetWindowRect(hwnd, ctypes.byref(rect)):
            raise CaptureError("WINDOW_QUERY_FAILED", "cannot obtain window bounds")
        return WindowSurface(hwnd, pid.value, (rect.left, rect.top, rect.right, rect.bottom))

    def render(self, surface: WindowSurface) -> bytes:
        from PIL import Image

        left, top, right, bottom = surface.bounds
        width, height = right - left, bottom - top
        dc = self.user.GetDC(surface.hwnd)
        if not dc:
            raise CaptureError("CAPTURE_FAILED", "cannot obtain window device context")
        memory = bitmap = previous = None
        try:
            memory = self.gdi.CreateCompatibleDC(dc)
            bitmap = self.gdi.CreateCompatibleBitmap(dc, width, height)
            if not memory or not bitmap:
                raise CaptureError("CAPTURE_FAILED", "cannot allocate window capture surface")
            previous = self.gdi.SelectObject(memory, bitmap)
            if not previous or previous == ctypes.c_void_p(-1).value:
                previous = None
                raise CaptureError("CAPTURE_FAILED", "cannot select capture bitmap")
            if not self.user.PrintWindow(surface.hwnd, memory, 0):
                raise CaptureError("CAPTURE_FAILED", "application refused PrintWindow")
            self.gdi.SelectObject(memory, previous)
            previous = None
            header = _BitmapHeader()
            header.biSize = ctypes.sizeof(header)
            header.biWidth, header.biHeight = width, -height
            header.biPlanes, header.biBitCount = 1, 32
            pixels = ctypes.create_string_buffer(width * height * 4)
            if self.gdi.GetDIBits(dc, bitmap, 0, height, pixels, ctypes.byref(header), 0) != height:
                raise CaptureError("CAPTURE_FAILED", "incomplete window bitmap read")
            image = Image.frombytes("RGB", (width, height), pixels.raw, "raw", "BGRX")
            output = io.BytesIO()
            image.save(output, format="PNG")
            return output.getvalue()
        finally:
            if previous:
                self.gdi.SelectObject(memory, previous)
            if bitmap:
                self.gdi.DeleteObject(bitmap)
            if memory:
                self.gdi.DeleteDC(memory)
            self.user.ReleaseDC(surface.hwnd, dc)


class DesktopCapture:
    def __init__(self, workspace: str | Path, *, allowed_hwnds: set[int],
                 allowed_pids: set[int] | None = None, backend: CaptureBackend | None = None,
                 max_pixels: int = 20_000_000):
        if max_pixels <= 0:
            raise CaptureError("BAD_LIMIT", "max_pixels must be positive")
        self.workspace = workspace
        self.allowed_hwnds = frozenset(allowed_hwnds)
        self.allowed_pids = None if allowed_pids is None else frozenset(allowed_pids)
        self.backend = backend
        self.max_pixels = max_pixels

    def capture(self, hwnd: int, target: str | Path) -> CaptureArtifact:
        from PIL import Image

        if hwnd not in self.allowed_hwnds:
            raise CaptureError("WINDOW_NOT_ALLOWED", "window is not explicitly authorized")
        backend = self.backend if self.backend is not None else Win32CaptureBackend()
        surface = backend.describe(hwnd)
        if surface.hwnd != hwnd or (self.allowed_pids is not None and surface.pid not in self.allowed_pids):
            raise CaptureError("PROCESS_NOT_ALLOWED", "window process is not authorized")
        left, top, right, bottom = surface.bounds
        width, height = right - left, bottom - top
        if width <= 0 or height <= 0 or width * height > self.max_pixels:
            raise CaptureError("BAD_BOUNDS", "invalid or excessive window capture bounds")
        data = backend.render(surface)
        if backend.describe(hwnd) != surface:
            raise CaptureError("WINDOW_CHANGED", "window identity or geometry changed during capture")
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.size != (width, height):
                raise CaptureError("BAD_CAPTURE", "backend returned incorrect image format or dimensions")
            image.load()
        result = write_file(self.workspace, target, data)
        return CaptureArtifact(result.path, hwnd, surface.pid, surface.bounds, result.sha256, result.size)


def main() -> int:
    import pytest

    rc = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "test_apex_043_desktop_capture.py"), "-q"])
    if rc == 0:
        print("APEX043_DESKTOP_CAPTURE_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
