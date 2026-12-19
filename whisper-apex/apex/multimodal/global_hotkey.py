"""Global hotkey launcher (Ctrl+Alt+A by default) to summon the APEX window (APEX2-106-R2).

On Windows, a dedicated thread registers the system-wide hotkey with
RegisterHotKey and pumps its own message queue. When WM_HOTKEY arrives, the
summon callback runs on that thread. The callback should only signal the UI,
not block.

  parse_hotkey("ctrl+alt+a") -> (modifiers, virtual_key)   validated, never guessed
  HotkeyLauncher(callback, spec).start()                   registers and pumps
  HotkeyLauncher.stop()                                    posts WM_QUIT, unregisters

Registration can fail if another application already owns the combination; that
is raised as HotkeyError with the Windows error code, not swallowed.
"""

from __future__ import annotations

import ctypes
import re
import threading
from ctypes import wintypes
from typing import Callable, Optional, Tuple

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

_MODS = {"ctrl": MOD_CONTROL, "control": MOD_CONTROL, "alt": MOD_ALT,
         "shift": MOD_SHIFT, "win": MOD_WIN}
_KEY_RE = re.compile(r"^[a-z0-9]$")
_FKEY_RE = re.compile(r"^f([1-9]|1[0-9]|2[0-4])$")
DEFAULT_HOTKEY = "ctrl+alt+a"


class HotkeyError(Exception):
    """Raised for malformed specs, registration failures, or start-up problems."""


def parse_hotkey(spec: str) -> Tuple[int, int]:
    if not isinstance(spec, str) or not spec.strip():
        raise HotkeyError("hotkey spec must be a non-empty string")
    parts = [p.strip().lower() for p in spec.split("+")]
    if any(p == "" for p in parts):
        raise HotkeyError(f"malformed hotkey: {spec!r}")
    *mod_parts, key = parts
    mods = 0
    for m in mod_parts:
        if m not in _MODS:
            raise HotkeyError(f"unknown modifier {m!r} in {spec!r}")
        flag = _MODS[m]
        if mods & flag:
            raise HotkeyError(f"duplicate modifier {m!r} in {spec!r}")
        mods |= flag
    if mods == 0:
        raise HotkeyError("a global hotkey needs at least one modifier")
    if _KEY_RE.match(key):
        vk = ord(key.upper())          # 'A'..'Z' and '0'..'9' share ASCII virtual-key codes
    elif _FKEY_RE.match(key):
        vk = 0x70 + int(key[1:]) - 1   # VK_F1 = 0x70
    else:
        raise HotkeyError(f"unsupported key {key!r} in {spec!r}")
    return mods, vk


class _MSG(ctypes.Structure):
    _fields_ = [("hwnd", wintypes.HWND), ("message", wintypes.UINT),
                ("wParam", wintypes.WPARAM), ("lParam", wintypes.LPARAM),
                ("time", wintypes.DWORD), ("pt", wintypes.POINT)]


class HotkeyLauncher:
    _ids = iter(range(0x5A01, 0x5AFF))

    def __init__(self, callback: Callable[[], None], spec: str = DEFAULT_HOTKEY) -> None:
        self._mods, self._vk = parse_hotkey(spec)
        self._callback = callback
        self._hotkey_id = next(HotkeyLauncher._ids)
        self._thread: Optional[threading.Thread] = None
        self._thread_id: Optional[int] = None
        self._ready = threading.Event()
        self._error: Optional[HotkeyError] = None
        self.fired = 0

    def start(self, timeout: float = 5.0) -> None:
        if self._thread is not None:
            raise HotkeyError("already started")
        self._thread = threading.Thread(target=self._pump, name="apex-hotkey", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            raise HotkeyError("hotkey thread did not start")
        if self._error is not None:
            raise self._error

    def stop(self, timeout: float = 5.0) -> None:
        if self._thread is None or self._thread_id is None:
            return
        ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        self._thread.join(timeout)
        self._thread = None

    def post_test_press(self) -> bool:
        """Inject a WM_HOTKEY into the pump queue, as the OS would on a real press."""
        if self._thread_id is None:
            raise HotkeyError("not running")
        return bool(ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_HOTKEY, self._hotkey_id, 0))

    def _pump(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        user32.RegisterHotKey.restype = wintypes.BOOL
        user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.PostThreadMessageW.restype = wintypes.BOOL
        self._thread_id = kernel32.GetCurrentThreadId()

        # Force creation of this thread's message queue before anything posts to it.
        msg = _MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

        if not user32.RegisterHotKey(None, self._hotkey_id, self._mods | MOD_NOREPEAT, self._vk):
            code = kernel32.GetLastError()
            self._error = HotkeyError(f"RegisterHotKey failed (Windows error {code}); "
                                      "the combination may already be in use")
            self._ready.set()
            return
        self._ready.set()
        try:
            while True:
                rc = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if rc in (0, -1):  # WM_QUIT or error
                    break
                if msg.message == WM_HOTKEY and msg.wParam == self._hotkey_id:
                    self.fired += 1
                    try:
                        self._callback()
                    except Exception:  # a broken summon handler must not kill the listener
                        pass
        finally:
            user32.UnregisterHotKey(None, self._hotkey_id)


def main() -> int:
    mods, vk = parse_hotkey(DEFAULT_HOTKEY)
    assert mods == MOD_CONTROL | MOD_ALT and vk == ord("A"), (mods, vk)
    print("global_hotkey self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
