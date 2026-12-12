"""APEX-041: platform-agnostic desktop capability interface.

Defines what a desktop backend *can* do - list windows, capture pixels, drive the
pointer, drive the keyboard - as small ``typing.Protocol`` s plus the shared data
types, errors and validators every adapter (APEX-042..045) builds on:

* ``WindowInfo`` / ``Rect`` / ``Screenshot`` / ``ActionResult`` data types.
* ``WindowLister`` / ``ScreenCapturer`` / ``PointerController`` /
  ``KeyboardController`` and the composite ``DesktopBackend``.
* ``DesktopCapabilities`` - an adapter states honestly what it implements; an
  unimplemented operation must raise ``DesktopError("UNSUPPORTED")``, never fake
  a result.
* Input safety by contract: every pointer/keyboard call takes ``dry_run`` and a
  target ``window_id``; coordinates outside the screen (or outside the targeted
  window) are rejected *before* anything happens, even in dry-run.
* ``MockDesktopBackend`` - complete in-memory backend (deterministic windows,
  valid PNG screenshots, action log) for tests and for developing the agent
  without touching a real desktop.
* ``Win32DesktopBackend`` - real, read-only window enumeration through ctypes
  (injectable ``Win32Api`` for tests). It advertises list-only: capture and input
  belong to APEX-043/044 and must come with the approval gate and emergency stop
  of APEX-045, so here they raise ``UNSUPPORTED`` instead of shipping unguarded
  ``SendInput``.
* ``run_conformance`` - a reusable suite any adapter can be put through; it only
  issues dry-run input unless the caller opts in with ``exercise_live_input``
  (meant for in-memory backends only).
"""
from __future__ import annotations

import re
import struct
import sys
import zlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional, Protocol, Sequence, runtime_checkable

from apex.contracts import ApexError, ToolResult


# ------------------------------------------------------------------ errors
class DesktopError(ApexError):
    """Codes: UNSUPPORTED, WINDOW_NOT_FOUND, OUT_OF_BOUNDS, INVALID_ARGUMENT, BACKEND_FAILURE."""

    def __init__(self, code: str, message: str, *, cause: Optional[str] = None):
        super().__init__(code, message, recoverable=code in ("WINDOW_NOT_FOUND", "OUT_OF_BOUNDS"), cause=cause)


# ------------------------------------------------------------------ data types
@dataclass(frozen=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def is_valid(self) -> bool:
        return self.width > 0 and self.height > 0

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom

    def intersect(self, other: "Rect") -> Optional["Rect"]:
        r = Rect(max(self.left, other.left), max(self.top, other.top), min(self.right, other.right), min(self.bottom, other.bottom))
        return r if r.is_valid() else None


@dataclass(frozen=True)
class WindowInfo:
    id: int
    title: str
    pid: int
    bounds: Rect
    visible: bool = True


@dataclass(frozen=True)
class Screenshot:
    png: bytes
    width: int
    height: int
    window_id: Optional[int] = None


@dataclass(frozen=True)
class ActionResult:
    action: str
    executed: bool  # False for a dry run: validated but nothing was done
    dry_run: bool
    detail: str = ""
    window_id: Optional[int] = None

    def to_tool_result(self, call_id: str, name: str) -> ToolResult:
        return ToolResult(call_id, name, True, f"{self.action}{' (dry-run)' if self.dry_run else ''}: {self.detail}",
                          metadata={"executed": self.executed, "dry_run": self.dry_run, "window_id": self.window_id})


class PointerButton(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    MIDDLE = "middle"


@dataclass(frozen=True)
class DesktopCapabilities:
    platform: str
    can_list_windows: bool = False
    can_capture: bool = False
    can_pointer: bool = False
    can_keyboard: bool = False

    def supports(self, feature: str) -> bool:
        return bool(getattr(self, f"can_{feature}", False))


# ------------------------------------------------------------------ protocols
@runtime_checkable
class WindowLister(Protocol):
    def list_windows(self) -> list: ...


@runtime_checkable
class ScreenCapturer(Protocol):
    def capture_window(self, window_id: int) -> Screenshot: ...
    def capture_region(self, region: Rect) -> Screenshot: ...


@runtime_checkable
class PointerController(Protocol):
    def move_to(self, x: int, y: int, *, window_id: Optional[int] = None, dry_run: bool = False) -> ActionResult: ...
    def click(self, x: int, y: int, *, button: PointerButton = PointerButton.LEFT, double: bool = False,
              window_id: Optional[int] = None, dry_run: bool = False) -> ActionResult: ...
    def scroll(self, x: int, y: int, dy: int, *, window_id: Optional[int] = None, dry_run: bool = False) -> ActionResult: ...


@runtime_checkable
class KeyboardController(Protocol):
    def type_text(self, text: str, *, window_id: Optional[int] = None, dry_run: bool = False) -> ActionResult: ...
    def press_keys(self, combo: str, *, window_id: Optional[int] = None, dry_run: bool = False) -> ActionResult: ...


@runtime_checkable
class DesktopBackend(WindowLister, ScreenCapturer, PointerController, KeyboardController, Protocol):
    platform: str

    def capabilities(self) -> DesktopCapabilities: ...
    def screen_bounds(self) -> Rect: ...


# ------------------------------------------------------------------ validators
MAX_TEXT = 4096
_MODIFIERS = {"ctrl", "shift", "alt", "win"}
_NAMED_KEYS = {"enter", "tab", "esc", "space", "backspace", "delete", "home", "end", "pageup", "pagedown",
               "up", "down", "left", "right", *[f"f{i}" for i in range(1, 13)]}


def validate_point(x: Any, y: Any, area: Rect, *, what: str = "screen") -> None:
    for v in (x, y):
        if isinstance(v, bool) or not isinstance(v, int):
            raise DesktopError("INVALID_ARGUMENT", f"coordinates must be ints, got {type(v).__name__}")
    if not area.contains(x, y):
        raise DesktopError("OUT_OF_BOUNDS", f"point ({x}, {y}) is outside the {what} bounds "
                                           f"[{area.left},{area.top} .. {area.right},{area.bottom})")


def validate_text(text: Any) -> str:
    if not isinstance(text, str) or text == "":
        raise DesktopError("INVALID_ARGUMENT", "text must be a non-empty string")
    if len(text) > MAX_TEXT:
        raise DesktopError("INVALID_ARGUMENT", f"text longer than {MAX_TEXT} characters")
    return text


def normalize_combo(combo: Any) -> str:
    """'Ctrl+Shift+S' -> 'ctrl+shift+s'. Exactly one non-modifier key, known modifiers only."""
    if not isinstance(combo, str) or not combo.strip():
        raise DesktopError("INVALID_ARGUMENT", "key combo must be a non-empty string")
    parts = [p.strip().lower() for p in combo.split("+")]
    if any(p == "" for p in parts):
        raise DesktopError("INVALID_ARGUMENT", f"malformed key combo {combo!r}")
    mods, keys = [p for p in parts if p in _MODIFIERS], [p for p in parts if p not in _MODIFIERS]
    if len(set(mods)) != len(mods):
        raise DesktopError("INVALID_ARGUMENT", f"duplicate modifier in {combo!r}")
    if len(keys) != 1:
        raise DesktopError("INVALID_ARGUMENT", f"key combo {combo!r} needs exactly one non-modifier key")
    k = keys[0]
    if not (len(k) == 1 and k.isalnum() or k in _NAMED_KEYS):
        raise DesktopError("INVALID_ARGUMENT", f"unknown key {k!r} in {combo!r}")
    order = [m for m in ("ctrl", "shift", "alt", "win") if m in mods]
    return "+".join(order + [k])


def filter_windows(windows: Sequence[WindowInfo], *, title_regex: Optional[str] = None,
                   pids: Optional[Sequence[int]] = None, ids: Optional[Sequence[int]] = None) -> list:
    """Allow-list helper: keep only windows matching every given criterion."""
    rx = re.compile(title_regex) if title_regex else None
    out = []
    for w in windows:
        if rx and not rx.search(w.title):
            continue
        if pids is not None and w.pid not in pids:
            continue
        if ids is not None and w.id not in ids:
            continue
        out.append(w)
    return out


# ------------------------------------------------------------------ PNG helpers
def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def encode_png(width: int, height: int, rgb: bytes) -> bytes:
    """Encode 8-bit RGB pixels (``width*height*3`` bytes) as a PNG."""
    if width <= 0 or height <= 0 or len(rgb) != width * height * 3:
        raise DesktopError("INVALID_ARGUMENT", f"need {width}x{height}x3 = {width * height * 3} RGB bytes, got {len(rgb)}")
    raw = b"".join(b"\x00" + rgb[y * width * 3:(y + 1) * width * 3] for y in range(height))
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b""))


def inspect_png(data: bytes) -> tuple:
    """Validate signature + chunk CRCs + IDAT inflation; return ``(width, height)``."""
    if not isinstance(data, (bytes, bytearray)) or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise DesktopError("INVALID_ARGUMENT", "not a PNG (bad signature)")
    pos, size, idat, seen_iend = 8, None, b"", False
    while pos + 8 <= len(data):
        (length,), tag = struct.unpack(">I", data[pos:pos + 4]), data[pos + 4:pos + 8]
        body, crc = data[pos + 8:pos + 8 + length], data[pos + 8 + length:pos + 12 + length]
        if len(body) != length or len(crc) != 4 or struct.unpack(">I", crc)[0] != zlib.crc32(tag + body) & 0xFFFFFFFF:
            raise DesktopError("INVALID_ARGUMENT", f"corrupt PNG chunk {tag!r}")
        if tag == b"IHDR":
            size = struct.unpack(">II", body[:8])
        elif tag == b"IDAT":
            idat += body
        elif tag == b"IEND":
            seen_iend = True
        pos += 12 + length
    if size is None or not seen_iend:
        raise DesktopError("INVALID_ARGUMENT", "PNG missing IHDR or IEND")
    try:
        zlib.decompress(idat)
    except zlib.error as exc:
        raise DesktopError("INVALID_ARGUMENT", f"PNG pixel data does not inflate: {exc}") from exc
    return size


# ------------------------------------------------------------------ shared adapter plumbing
class _GuardedInputMixin:
    """Validation every adapter's input methods share. Adapters call these first."""

    def _target_area(self, window_id: Optional[int]) -> Rect:
        if window_id is None:
            return self.screen_bounds()  # type: ignore[attr-defined]
        for w in self.list_windows():  # type: ignore[attr-defined]
            if w.id == window_id:
                return w.bounds
        raise DesktopError("WINDOW_NOT_FOUND", f"window {window_id} is not among the visible windows")

    def _check_point(self, x: int, y: int, window_id: Optional[int]) -> None:
        validate_point(x, y, self.screen_bounds())  # type: ignore[attr-defined]
        if window_id is not None:
            validate_point(x, y, self._target_area(window_id), what=f"window {window_id}")


class MockDesktopBackend(_GuardedInputMixin):
    """Complete deterministic in-memory desktop. Never touches a real screen."""

    platform = "mock"

    def __init__(self, windows: Optional[Sequence[WindowInfo]] = None, screen: Rect = Rect(0, 0, 1280, 720)):
        self._screen = screen
        self._windows = list(windows) if windows is not None else [
            WindowInfo(101, "Editor - main.py", 4001, Rect(0, 0, 640, 480)),
            WindowInfo(102, "Terminal", 4002, Rect(640, 0, 1280, 360)),
            WindowInfo(103, "Hidden helper", 4003, Rect(10, 10, 50, 50), visible=False),
        ]
        self.pointer = (0, 0)
        self.typed: dict = {}
        self.keys_pressed: list = []
        self.log: list = []  # executed actions
        self.dry_runs: list = []  # validated-only actions

    def capabilities(self) -> DesktopCapabilities:
        return DesktopCapabilities("mock", True, True, True, True)

    def screen_bounds(self) -> Rect:
        return self._screen

    def list_windows(self) -> list:
        return [w for w in self._windows if w.visible]

    # -- capture
    def _png(self, w: int, h: int, seed: int) -> bytes:
        px = bytes([(seed * 37) % 256, (seed * 91) % 256, (seed * 53) % 256]) * (w * h)
        return encode_png(w, h, px)

    def capture_window(self, window_id: int) -> Screenshot:
        for w in self.list_windows():
            if w.id == window_id:
                b = w.bounds.intersect(self._screen) or w.bounds
                return Screenshot(self._png(b.width, b.height, window_id), b.width, b.height, window_id)
        raise DesktopError("WINDOW_NOT_FOUND", f"window {window_id} is not among the visible windows")

    def capture_region(self, region: Rect) -> Screenshot:
        if not isinstance(region, Rect) or not region.is_valid():
            raise DesktopError("INVALID_ARGUMENT", "region must have positive width and height")
        r = region.intersect(self._screen)
        if r is None:
            raise DesktopError("OUT_OF_BOUNDS", "region lies entirely outside the screen")
        return Screenshot(self._png(r.width, r.height, r.left + r.top), r.width, r.height, None)

    # -- input
    def _do(self, action: str, detail: str, window_id: Optional[int], dry_run: bool, effect: Callable[[], None]) -> ActionResult:
        if dry_run:
            self.dry_runs.append((action, detail, window_id))
            return ActionResult(action, False, True, detail, window_id)
        effect()
        self.log.append((action, detail, window_id))
        return ActionResult(action, True, False, detail, window_id)

    def move_to(self, x, y, *, window_id=None, dry_run=False) -> ActionResult:
        self._check_point(x, y, window_id)
        return self._do("move_to", f"({x},{y})", window_id, dry_run, lambda: setattr(self, "pointer", (x, y)))

    def click(self, x, y, *, button=PointerButton.LEFT, double=False, window_id=None, dry_run=False) -> ActionResult:
        self._check_point(x, y, window_id)
        if not isinstance(button, PointerButton):
            raise DesktopError("INVALID_ARGUMENT", f"button must be a PointerButton, got {button!r}")
        return self._do("click", f"({x},{y}) {button.value}{' x2' if double else ''}", window_id, dry_run,
                        lambda: setattr(self, "pointer", (x, y)))

    def scroll(self, x, y, dy, *, window_id=None, dry_run=False) -> ActionResult:
        self._check_point(x, y, window_id)
        if isinstance(dy, bool) or not isinstance(dy, int) or dy == 0:
            raise DesktopError("INVALID_ARGUMENT", "scroll amount must be a non-zero int")
        return self._do("scroll", f"({x},{y}) dy={dy}", window_id, dry_run, lambda: setattr(self, "pointer", (x, y)))

    def type_text(self, text, *, window_id=None, dry_run=False) -> ActionResult:
        text = validate_text(text)
        if window_id is not None:
            self._target_area(window_id)  # must exist and be visible
        return self._do("type_text", f"{len(text)} chars", window_id, dry_run,
                        lambda: self.typed.__setitem__(window_id, self.typed.get(window_id, "") + text))

    def press_keys(self, combo, *, window_id=None, dry_run=False) -> ActionResult:
        norm = normalize_combo(combo)
        if window_id is not None:
            self._target_area(window_id)
        return self._do("press_keys", norm, window_id, dry_run, lambda: self.keys_pressed.append((window_id, norm)))


# ------------------------------------------------------------------ Win32 (read-only here)
@dataclass(frozen=True)
class RawWindow:
    hwnd: int
    title: str
    pid: int
    rect: tuple  # (left, top, right, bottom)
    visible: bool
    cloaked: bool = False


class Win32Api(Protocol):
    def enum_windows(self) -> list: ...
    def screen_rect(self) -> tuple: ...


class RealWin32Api:
    """ctypes binding for read-only enumeration (EnumWindows, GetWindowTextW, GetWindowRect, ...)."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise DesktopError("UNSUPPORTED", "RealWin32Api needs Windows")
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes  # noqa: PLC0415
        self._c, self._w = ctypes, wintypes
        self._u = ctypes.WinDLL("user32", use_last_error=True)
        self._u.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        self._u.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self._u.IsWindowVisible.argtypes = [wintypes.HWND]
        self._u.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self._u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        try:
            self._dwm = ctypes.WinDLL("dwmapi")
        except OSError:  # pragma: no cover
            self._dwm = None

    def _cloaked(self, hwnd: int) -> bool:
        if self._dwm is None:
            return False
        v = self._c.c_int(0)
        hr = self._dwm.DwmGetWindowAttribute(self._w.HWND(hwnd), 14, self._c.byref(v), self._c.sizeof(v))  # DWMWA_CLOAKED
        return hr == 0 and v.value != 0

    def enum_windows(self) -> list:
        c, w, u = self._c, self._w, self._u
        out: list = []

        @c.WINFUNCTYPE(c.c_bool, w.HWND, w.LPARAM)
        def cb(hwnd, _lp):
            n = u.GetWindowTextLengthW(hwnd)
            buf = c.create_unicode_buffer(n + 1)
            if n:
                u.GetWindowTextW(hwnd, buf, n + 1)
            r, pid = w.RECT(), w.DWORD()
            u.GetWindowRect(hwnd, c.byref(r))
            u.GetWindowThreadProcessId(hwnd, c.byref(pid))
            out.append(RawWindow(int(hwnd or 0), buf.value, int(pid.value), (r.left, r.top, r.right, r.bottom),
                                 bool(u.IsWindowVisible(hwnd)), self._cloaked(int(hwnd or 0))))
            return True

        u.EnumWindows(cb, 0)
        return out

    def screen_rect(self) -> tuple:
        u = self._u
        return (u.GetSystemMetrics(76), u.GetSystemMetrics(77),  # SM_XVIRTUALSCREEN / SM_YVIRTUALSCREEN
                u.GetSystemMetrics(76) + u.GetSystemMetrics(78), u.GetSystemMetrics(77) + u.GetSystemMetrics(79))


class Win32DesktopBackend(_GuardedInputMixin):
    """Window enumeration only. Capture / input are separate, safety-gated tickets (APEX-043..045)."""

    platform = "win32"

    def __init__(self, api: Optional[Win32Api] = None):
        self._api = api if api is not None else RealWin32Api()

    def capabilities(self) -> DesktopCapabilities:
        return DesktopCapabilities("win32", can_list_windows=True)

    def screen_bounds(self) -> Rect:
        return Rect(*self._api.screen_rect())

    def list_windows(self) -> list:
        out = []
        for rw in self._api.enum_windows():
            if not rw.visible or rw.cloaked or not rw.title.strip():
                continue
            rect = Rect(*rw.rect)
            if not rect.is_valid():
                continue
            out.append(WindowInfo(int(rw.hwnd), rw.title, int(rw.pid), rect, True))
        return out

    def _unsupported(self, what: str, ticket: str):
        raise DesktopError("UNSUPPORTED", f"win32 backend does not implement {what} yet ({ticket}; "
                                          f"input requires the APEX-045 approval gate)")

    def capture_window(self, window_id):
        self._unsupported("screen capture", "APEX-043")

    def capture_region(self, region):
        self._unsupported("screen capture", "APEX-043")

    def move_to(self, x, y, *, window_id=None, dry_run=False):
        self._unsupported("pointer control", "APEX-044")

    def click(self, x, y, *, button=PointerButton.LEFT, double=False, window_id=None, dry_run=False):
        self._unsupported("pointer control", "APEX-044")

    def scroll(self, x, y, dy, *, window_id=None, dry_run=False):
        self._unsupported("pointer control", "APEX-044")

    def type_text(self, text, *, window_id=None, dry_run=False):
        self._unsupported("keyboard input", "APEX-044")

    def press_keys(self, combo, *, window_id=None, dry_run=False):
        self._unsupported("keyboard input", "APEX-044")


# ------------------------------------------------------------------ conformance suite
@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class ConformanceReport:
    platform: str
    checks: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def failed(self) -> list:
        return [c for c in self.checks if not c.ok]

    def names(self) -> list:
        return [c.name for c in self.checks]

    def summary(self) -> str:
        bad = "; ".join(f"{c.name}: {c.detail}" for c in self.failed)
        return f"{self.platform}: {len(self.checks) - len(self.failed)}/{len(self.checks)} checks passed" + (f" - FAILED {bad}" if bad else "")


def _raises(code: str, fn: Callable[[], Any]) -> tuple:
    try:
        fn()
    except DesktopError as e:
        return (e.code == code, f"raised {e.code}" if e.code != code else "")
    except Exception as e:  # noqa: BLE001
        return (False, f"raised {type(e).__name__}, not DesktopError")
    return (False, f"did not raise {code}")


def run_conformance(backend: Any, *, exercise_live_input: bool = False) -> ConformanceReport:
    """Run every applicable check. ``exercise_live_input`` additionally performs REAL (non-dry-run)
    input actions; only enable it for in-memory backends."""
    caps = backend.capabilities()
    rep = ConformanceReport(caps.platform)

    def check(name: str, ok: bool, detail: str = "") -> None:
        rep.checks.append(CheckResult(name, bool(ok), detail))

    def guarded(name: str, fn: Callable[[], Optional[str]]) -> None:
        try:
            msg = fn()
            check(name, msg is None, msg or "")
        except Exception as e:  # noqa: BLE001
            check(name, False, f"{type(e).__name__}: {e}")

    check("protocol-shape", isinstance(backend, DesktopBackend) and isinstance(caps, DesktopCapabilities) and caps.platform == backend.platform,
          "backend must satisfy DesktopBackend and report capabilities.platform == backend.platform")
    screen = backend.screen_bounds()
    check("screen-bounds-valid", isinstance(screen, Rect) and screen.is_valid(), f"screen_bounds()={screen!r}")

    wins: list = []
    if caps.can_list_windows:
        def listing() -> Optional[str]:
            nonlocal wins
            wins = backend.list_windows()
            if not isinstance(wins, list) or not all(isinstance(w, WindowInfo) for w in wins):
                return "list_windows() must return list[WindowInfo]"
            if len({w.id for w in wins}) != len(wins):
                return "window ids must be unique"
            for w in wins:
                if not isinstance(w.id, int) or not isinstance(w.pid, int) or w.pid < 0 or not isinstance(w.title, str):
                    return f"bad field types on {w!r}"
                if not w.bounds.is_valid():
                    return f"window {w.id} has empty/inverted bounds {w.bounds!r}"
                if not w.visible:
                    return f"invisible window {w.id} returned"
            return None
        guarded("list-windows", listing)
    else:
        check("list-unsupported", *_raises("UNSUPPORTED", backend.list_windows))

    first = wins[0] if wins else None

    if caps.can_capture:
        if first is not None:
            def cap_window() -> Optional[str]:
                s = backend.capture_window(first.id)
                w, h = inspect_png(s.png)
                if (w, h) != (s.width, s.height):
                    return f"PNG is {w}x{h} but Screenshot says {s.width}x{s.height}"
                visible = first.bounds.intersect(screen) or first.bounds
                if (s.width, s.height) != (visible.width, visible.height):
                    return f"capture {s.width}x{s.height} != window {visible.width}x{visible.height}"
                return None if s.window_id == first.id else "Screenshot.window_id mismatch"
            guarded("capture-window", cap_window)
        guarded("capture-region", lambda: None if inspect_png(backend.capture_region(Rect(screen.left, screen.top, screen.left + 4, screen.top + 4)).png) == (4, 4) else "region PNG wrong size")
        check("capture-missing-window", *_raises("WINDOW_NOT_FOUND", lambda: backend.capture_window(-987654321)))
        check("capture-empty-region", *_raises("INVALID_ARGUMENT", lambda: backend.capture_region(Rect(5, 5, 5, 9))))
    else:
        check("capture-unsupported", *_raises("UNSUPPORTED", lambda: backend.capture_region(Rect(0, 0, 4, 4))))

    inside = (screen.left + 1, screen.top + 1)
    outside = (screen.right + 5, screen.bottom + 5)
    if caps.can_pointer:
        def ptr_dry() -> Optional[str]:
            r = backend.move_to(*inside, dry_run=True)
            c = backend.click(*inside, dry_run=True)
            s = backend.scroll(*inside, -3, dry_run=True)
            if not all(isinstance(x, ActionResult) and x.dry_run and not x.executed for x in (r, c, s)):
                return "dry-run pointer actions must return ActionResult(dry_run=True, executed=False)"
            return None
        guarded("pointer-dry-run", ptr_dry)
        check("pointer-rejects-offscreen", *_raises("OUT_OF_BOUNDS", lambda: backend.click(*outside, dry_run=True)))
        check("pointer-rejects-non-int", *_raises("INVALID_ARGUMENT", lambda: backend.move_to(1.5, 2, dry_run=True)))
        check("pointer-rejects-bool", *_raises("INVALID_ARGUMENT", lambda: backend.move_to(True, 2, dry_run=True)))
        check("pointer-rejects-zero-scroll", *_raises("INVALID_ARGUMENT", lambda: backend.scroll(*inside, 0, dry_run=True)))
        if first is not None:
            far = (first.bounds.right + 1, first.bounds.bottom + 1)
            if screen.contains(*far):
                check("pointer-respects-target-window", *_raises("OUT_OF_BOUNDS", lambda: backend.click(*far, window_id=first.id, dry_run=True)))
            check("pointer-missing-window", *_raises("WINDOW_NOT_FOUND", lambda: backend.click(*inside, window_id=-987654321, dry_run=True)))
    else:
        check("pointer-unsupported", *_raises("UNSUPPORTED", lambda: backend.move_to(*inside, dry_run=True)))

    if caps.can_keyboard:
        def key_dry() -> Optional[str]:
            a = backend.type_text("hello", dry_run=True)
            b = backend.press_keys("Ctrl+S", dry_run=True)
            if not all(isinstance(x, ActionResult) and x.dry_run and not x.executed for x in (a, b)):
                return "dry-run keyboard actions must return ActionResult(dry_run=True, executed=False)"
            return None
        guarded("keyboard-dry-run", key_dry)
        check("keyboard-rejects-empty-text", *_raises("INVALID_ARGUMENT", lambda: backend.type_text("", dry_run=True)))
        check("keyboard-rejects-huge-text", *_raises("INVALID_ARGUMENT", lambda: backend.type_text("x" * (MAX_TEXT + 1), dry_run=True)))
        check("keyboard-rejects-bad-combo", *_raises("INVALID_ARGUMENT", lambda: backend.press_keys("ctrl+", dry_run=True)))
        check("keyboard-missing-window", *_raises("WINDOW_NOT_FOUND", lambda: backend.type_text("a", window_id=-987654321, dry_run=True)))
    else:
        check("keyboard-unsupported", *_raises("UNSUPPORTED", lambda: backend.type_text("a", dry_run=True)))

    if exercise_live_input and caps.can_pointer and caps.can_keyboard:
        def live() -> Optional[str]:
            m = backend.move_to(*inside)
            t = backend.type_text("x")
            return None if m.executed and not m.dry_run and t.executed else "live actions must report executed=True"
        guarded("live-input-executes", live)
    return rep


__all__ = ["ActionResult", "CheckResult", "ConformanceReport", "DesktopBackend", "DesktopCapabilities", "DesktopError",
           "KeyboardController", "MockDesktopBackend", "PointerButton", "PointerController", "RawWindow", "Rect",
           "RealWin32Api", "ScreenCapturer", "Screenshot", "Win32Api", "Win32DesktopBackend", "WindowInfo",
           "WindowLister", "encode_png", "filter_windows", "inspect_png", "normalize_combo", "run_conformance",
           "validate_point", "validate_text"]
