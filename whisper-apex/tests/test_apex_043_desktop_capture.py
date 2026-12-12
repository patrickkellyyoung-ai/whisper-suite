"""Window capture acceptance, including a real owned Win32 application."""
import ctypes
import hashlib
import io
import os
import sys
from ctypes import wintypes
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.tools.desktop_capture import CaptureError, DesktopCapture, WindowSurface
from apex.tools.fs_write import WriteError


class PatternSurface:
    def __init__(self):
        self.surface = WindowSurface(123, 456, (10, 20, 42, 44))
        self.rendered = 0

    def describe(self, hwnd):
        return self.surface

    def render(self, surface):
        self.rendered += 1
        output = io.BytesIO()
        image = Image.new("RGB", (32, 24), "red")
        image.putpixel((7, 8), (0, 255, 0))
        image.save(output, "PNG")
        return output.getvalue()


def test_pattern_surface_png_pixels_and_artifact(tmp_path):
    backend = PatternSurface()
    capture = DesktopCapture(tmp_path, allowed_hwnds={123}, allowed_pids={456}, backend=backend)
    artifact = capture.capture(123, Path("captures") / "step.png")
    data = Path(artifact.path).read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert artifact.sha256 == hashlib.sha256(data).hexdigest()
    assert artifact.size == len(data) and artifact.bounds == backend.surface.bounds
    with Image.open(artifact.path) as image:
        assert image.size == (32, 24)
        assert image.getpixel((7, 8)) == (0, 255, 0)
    with pytest.raises(WriteError):
        capture.capture(123, Path("captures") / "step.png")


def test_authorization_denies_before_render(tmp_path):
    backend = PatternSurface()
    capture = DesktopCapture(tmp_path, allowed_hwnds={123}, allowed_pids={999}, backend=backend)
    with pytest.raises(CaptureError) as error:
        capture.capture(123, "denied.png")
    assert error.value.code == "PROCESS_NOT_ALLOWED"
    with pytest.raises(CaptureError) as error:
        capture.capture(321, "denied.png")
    assert error.value.code == "WINDOW_NOT_ALLOWED"
    assert backend.rendered == 0 and not list(tmp_path.iterdir())


def test_limits_and_workspace_escape(tmp_path):
    backend = PatternSurface()
    capture = DesktopCapture(tmp_path, allowed_hwnds={123}, backend=backend, max_pixels=2)
    with pytest.raises(CaptureError) as error:
        capture.capture(123, "large.png")
    assert error.value.code == "BAD_BOUNDS" and backend.rendered == 0
    work = tmp_path / "work"
    work.mkdir()
    capture = DesktopCapture(work, allowed_hwnds={123}, backend=backend)
    with pytest.raises(WriteError):
        capture.capture(123, tmp_path / "outside.png")
    assert not (tmp_path / "outside.png").exists()


def test_changed_window_is_not_published(tmp_path):
    class MovingSurface(PatternSurface):
        def render(self, surface):
            data = super().render(surface)
            self.surface = WindowSurface(123, 999, surface.bounds)
            return data

    capture = DesktopCapture(tmp_path, allowed_hwnds={123}, backend=MovingSurface())
    with pytest.raises(CaptureError) as error:
        capture.capture(123, "changed.png")
    assert error.value.code == "WINDOW_CHANGED"
    assert not list(tmp_path.iterdir())


def test_incorrect_dimensions_rejected(tmp_path):
    backend = PatternSurface()
    backend.surface = WindowSurface(123, 456, (0, 0, 10, 10))
    with pytest.raises(CaptureError) as error:
        DesktopCapture(tmp_path, allowed_hwnds={123}, backend=backend).capture(123, "bad.png")
    assert error.value.code == "BAD_CAPTURE"
    assert not list(tmp_path.iterdir())


def test_real_owned_window_capture(tmp_path):
    if os.name != "nt":
        pytest.fail("real Win32 acceptance requires Windows")
    user = ctypes.WinDLL("user32")
    gdi = ctypes.WinDLL("gdi32")
    kernel = ctypes.WinDLL("kernel32")
    procedure_type = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT,
                                       wintypes.WPARAM, wintypes.LPARAM)

    class WindowClass(ctypes.Structure):
        _fields_ = [("style", wintypes.UINT), ("procedure", procedure_type),
                    ("class_extra", ctypes.c_int), ("window_extra", ctypes.c_int),
                    ("instance", wintypes.HINSTANCE), ("icon", wintypes.HANDLE),
                    ("cursor", wintypes.HANDLE), ("brush", wintypes.HANDLE),
                    ("menu", wintypes.LPCWSTR), ("name", wintypes.LPCWSTR)]

    kernel.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel.GetModuleHandleW.restype = wintypes.HMODULE
    gdi.CreateSolidBrush.argtypes = [wintypes.DWORD]
    gdi.CreateSolidBrush.restype = wintypes.HBRUSH
    user.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user.FillRect.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.HBRUSH]
    user.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user.DefWindowProcW.restype = ctypes.c_ssize_t
    user.RegisterClassW.argtypes = [ctypes.POINTER(WindowClass)]
    user.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR,
                                   wintypes.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, wintypes.HWND, wintypes.HMENU,
                                   wintypes.HINSTANCE, ctypes.c_void_p]
    user.CreateWindowExW.restype = wintypes.HWND
    user.DestroyWindow.argtypes = [wintypes.HWND]
    user.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
    instance = kernel.GetModuleHandleW(None)
    brush = gdi.CreateSolidBrush(0x4020E0)

    @procedure_type
    def procedure(hwnd, message, wparam, lparam):
        if message in (0x0317, 0x0318):  # WM_PRINT / WM_PRINTCLIENT
            rect = wintypes.RECT()
            user.GetClientRect(hwnd, ctypes.byref(rect))
            user.FillRect(wparam, ctypes.byref(rect), brush)
            return 0
        return user.DefWindowProcW(hwnd, message, wparam, lparam)

    name = f"APEXCaptureOwned{os.getpid()}_{id(tmp_path)}"
    window_class = WindowClass()
    window_class.procedure, window_class.instance = procedure, instance
    window_class.brush, window_class.name = brush, name
    assert user.RegisterClassW(ctypes.byref(window_class))
    hwnd = None
    try:
        hwnd = user.CreateWindowExW(0, name, "APEX owned capture acceptance",
                                   0x90000000, 40, 40, 96, 80, None, None, instance, None)
        assert hwnd
        capture = DesktopCapture(tmp_path, allowed_hwnds={hwnd}, allowed_pids={os.getpid()})
        artifact = capture.capture(hwnd, "owned-window.png")
        assert artifact.pid == os.getpid() and artifact.hwnd == hwnd
        with Image.open(artifact.path) as image:
            assert image.size == (96, 80)
            assert image.getpixel((48, 40)) == (224, 32, 64)
    finally:
        if hwnd:
            assert user.DestroyWindow(hwnd)
        assert user.UnregisterClassW(name, instance)


def main():
    rc = pytest.main([__file__, "-q"])
    if rc == 0:
        print("APEX043_DESKTOP_CAPTURE_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
