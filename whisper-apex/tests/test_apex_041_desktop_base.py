"""APEX-041: desktop capability interface - mock and Win32 adapter conformance.

Safety note: nothing here moves the pointer, types, or captures the real screen.
The mock is in-memory; the Win32 adapter only *enumerates* windows (read-only),
its capture/input methods raise UNSUPPORTED, and the conformance suite only
issues dry-run input to non-mock backends.

Pass token: ``APEX-041 PASS`` (printed when run directly).
"""
import struct
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ApexError, ToolResult  # noqa: E402
from apex.tools.desktop_base import (  # noqa: E402
    ActionResult, DesktopBackend, DesktopCapabilities, DesktopError, KeyboardController, MockDesktopBackend,
    PointerButton, PointerController, RawWindow, Rect, ScreenCapturer, Screenshot, Win32DesktopBackend,
    WindowInfo, WindowLister, encode_png, filter_windows, inspect_png, normalize_combo, run_conformance,
    validate_point, validate_text,
)


# ------------------------------------------------------------------ helpers
class FakeApi:
    """Win32Api double: a fixed set of raw windows, no real desktop involved."""

    def __init__(self, raws, screen=(0, 0, 1920, 1080)):
        self.raws, self.screen = raws, screen

    def enum_windows(self):
        return list(self.raws)

    def screen_rect(self):
        return self.screen


RAW = [
    RawWindow(0x10, "Notepad", 111, (0, 0, 800, 600), True),
    RawWindow(0x11, "Settings", 222, (800, 0, 1600, 600), True),
    RawWindow(0x12, "Invisible", 333, (0, 0, 10, 10), False),
    RawWindow(0x13, "Cloaked UWP", 444, (0, 0, 100, 100), True, cloaked=True),
    RawWindow(0x14, "   ", 555, (0, 0, 100, 100), True),
    RawWindow(0x15, "ZeroSize", 666, (50, 50, 50, 90), True),
    RawWindow(0x16, "Inverted", 777, (90, 90, 10, 10), True),
]


def must_raise(code, fn):
    with pytest.raises(DesktopError) as ei:
        fn()
    assert ei.value.code == code, ei.value
    return ei.value


def conformance_failures(backend, **kw):
    return {c.name for c in run_conformance(backend, **kw).failed}


# ------------------------------------------------------------------ the two required conformances
def test_mock_backend_is_fully_conformant_including_live_in_memory_input():
    rep = run_conformance(MockDesktopBackend(), exercise_live_input=True)
    assert rep.ok, rep.summary()
    names = set(rep.names())
    for needed in ("protocol-shape", "list-windows", "capture-window", "capture-region", "capture-missing-window",
                   "pointer-dry-run", "pointer-rejects-offscreen", "pointer-respects-target-window",
                   "keyboard-dry-run", "keyboard-rejects-bad-combo", "live-input-executes"):
        assert needed in names, needed
    assert len(rep.checks) >= 20


def test_win32_adapter_with_injected_api_is_conformant_and_list_only():
    b = Win32DesktopBackend(FakeApi(RAW))
    rep = run_conformance(b)
    assert rep.ok, rep.summary()
    assert b.capabilities() == DesktopCapabilities("win32", can_list_windows=True)
    names = set(rep.names())
    assert {"list-windows", "capture-unsupported", "pointer-unsupported", "keyboard-unsupported"} <= names
    assert "capture-window" not in names and "pointer-dry-run" not in names


def test_win32_window_listing_filters_hidden_cloaked_untitled_and_degenerate_windows():
    b = Win32DesktopBackend(FakeApi(RAW))
    wins = b.list_windows()
    assert [(w.id, w.title, w.pid) for w in wins] == [(0x10, "Notepad", 111), (0x11, "Settings", 222)]
    assert wins[0].bounds == Rect(0, 0, 800, 600) and all(w.visible for w in wins)
    assert b.screen_bounds() == Rect(0, 0, 1920, 1080)


def test_win32_unimplemented_operations_raise_unsupported_and_name_the_owning_ticket():
    b = Win32DesktopBackend(FakeApi(RAW))
    calls = {
        "APEX-043": [lambda: b.capture_window(0x10), lambda: b.capture_region(Rect(0, 0, 4, 4))],
        "APEX-044": [lambda: b.move_to(1, 1), lambda: b.click(1, 1), lambda: b.scroll(1, 1, 2),
                     lambda: b.type_text("a"), lambda: b.press_keys("ctrl+s"), lambda: b.click(1, 1, dry_run=True)],
    }
    for ticket, fns in calls.items():
        for fn in fns:
            err = must_raise("UNSUPPORTED", fn)
            assert ticket in err.message
    assert "APEX-045" in must_raise("UNSUPPORTED", lambda: b.move_to(1, 1)).message


@pytest.mark.skipif(sys.platform != "win32", reason="real Win32 enumeration needs Windows")
def test_real_win32_enumeration_is_read_only_and_conformant():
    b = Win32DesktopBackend()  # real ctypes API; only EnumWindows & friends are ever called
    wins = b.list_windows()
    assert wins, "a Windows desktop session always has at least one titled visible window"
    assert all(isinstance(w, WindowInfo) and w.bounds.is_valid() and w.pid > 0 and w.title.strip() for w in wins)
    assert len({w.id for w in wins}) == len(wins)
    assert b.screen_bounds().is_valid()
    rep = run_conformance(b)
    assert rep.ok, rep.summary()


# ------------------------------------------------------------------ negative controls: the suite must FAIL bad adapters
class LiarCaps(MockDesktopBackend):
    """Claims capture but implements none of it."""

    def capture_window(self, window_id):
        raise DesktopError("UNSUPPORTED", "nope")

    def capture_region(self, region):
        raise DesktopError("UNSUPPORTED", "nope")


class DupIds(MockDesktopBackend):
    def list_windows(self):
        ws = super().list_windows()
        return ws + [ws[0]]


class InvertedBounds(MockDesktopBackend):
    def list_windows(self):
        return [WindowInfo(1, "bad", 9, Rect(10, 10, 5, 5))]


class ExecutesDuringDryRun(MockDesktopBackend):
    def click(self, x, y, **kw):
        self._check_point(x, y, kw.get("window_id"))
        return ActionResult("click", True, False, "did it anyway")


class AcceptsOffscreen(MockDesktopBackend):
    def _check_point(self, x, y, window_id):
        return None


class IgnoresTargetWindow(MockDesktopBackend):
    def _check_point(self, x, y, window_id):
        validate_point(x, y, self.screen_bounds())


class BadPng(MockDesktopBackend):
    def capture_window(self, window_id):
        return Screenshot(b"not a png", 10, 10, window_id)


class WrongSizePng(MockDesktopBackend):
    def capture_window(self, window_id):
        return Screenshot(encode_png(2, 2, bytes(12)), 2, 2, window_id)


class FakesUnsupportedInput(Win32DesktopBackend):
    """Reports no pointer capability yet fabricates a success instead of raising UNSUPPORTED."""

    def move_to(self, x, y, *, window_id=None, dry_run=False):
        return ActionResult("move_to", True, False, "pretend")


class WrongPlatform(MockDesktopBackend):
    platform = "other"


class NonDesktopErrors(MockDesktopBackend):
    def capture_region(self, region):
        raise KeyError("leaks a raw KeyError")


@pytest.mark.parametrize("bad, expected_failures", [
    (LiarCaps(), {"capture-window", "capture-region"}),
    (DupIds(), {"list-windows"}),
    (InvertedBounds(), {"list-windows"}),
    (ExecutesDuringDryRun(), {"pointer-dry-run"}),
    (AcceptsOffscreen(), {"pointer-rejects-offscreen", "pointer-respects-target-window"}),
    (IgnoresTargetWindow(), {"pointer-respects-target-window"}),
    (BadPng(), {"capture-window"}),
    (WrongSizePng(), {"capture-window"}),
    (WrongPlatform(), {"protocol-shape"}),
    (NonDesktopErrors(), {"capture-region"}),
], ids=lambda v: type(v).__name__ if not isinstance(v, set) else "")
def test_conformance_suite_catches_broken_adapters(bad, expected_failures):
    failed = conformance_failures(bad)
    assert expected_failures <= failed, f"expected {expected_failures} to fail, got {failed}"
    assert not run_conformance(bad).ok


def test_conformance_catches_fabricated_success_for_an_unsupported_capability():
    b = FakesUnsupportedInput(FakeApi(RAW))
    assert "pointer-unsupported" in conformance_failures(b)


# ------------------------------------------------------------------ mock behaviour
def test_dry_run_validates_but_changes_nothing_while_live_actions_execute():
    m = MockDesktopBackend()
    r = m.click(10, 10, dry_run=True)
    assert (r.executed, r.dry_run, r.action) == (False, True, "click")
    m.type_text("secret", window_id=101, dry_run=True)
    m.press_keys("ctrl+s", dry_run=True)
    assert m.pointer == (0, 0) and m.typed == {} and m.keys_pressed == [] and m.log == []
    assert [a[0] for a in m.dry_runs] == ["click", "type_text", "press_keys"]
    r = m.click(10, 20, button=PointerButton.RIGHT, double=True)
    assert r.executed and not r.dry_run and m.pointer == (10, 20) and "right x2" in r.detail
    m.type_text("hi ", window_id=101)
    m.type_text("there", window_id=101)
    m.press_keys("Ctrl+Shift+S", window_id=102)
    assert m.typed == {101: "hi there"} and m.keys_pressed == [(102, "ctrl+shift+s")]
    assert [a[0] for a in m.log] == ["click", "type_text", "type_text", "press_keys"]


def test_pointer_targets_are_bounds_checked_before_anything_happens_even_in_dry_run():
    m = MockDesktopBackend()
    must_raise("OUT_OF_BOUNDS", lambda: m.click(2000, 10, dry_run=True))
    must_raise("OUT_OF_BOUNDS", lambda: m.click(-1, 10))
    must_raise("OUT_OF_BOUNDS", lambda: m.move_to(1280, 0))  # right edge is exclusive
    must_raise("OUT_OF_BOUNDS", lambda: m.click(700, 400, window_id=101))  # on screen, outside window 101
    assert m.click(639, 479, window_id=101).executed  # last pixel inside the window
    must_raise("OUT_OF_BOUNDS", lambda: m.click(640, 479, window_id=101))
    must_raise("WINDOW_NOT_FOUND", lambda: m.click(5, 5, window_id=103))  # hidden windows are not targets
    must_raise("WINDOW_NOT_FOUND", lambda: m.type_text("x", window_id=9999))
    for bad in ((1.5, 2), ("1", 2), (True, 2), (None, 2)):
        must_raise("INVALID_ARGUMENT", lambda b=bad: m.move_to(*b))
    must_raise("INVALID_ARGUMENT", lambda: m.scroll(5, 5, 0))
    must_raise("INVALID_ARGUMENT", lambda: m.click(5, 5, button="left"))
    must_raise("INVALID_ARGUMENT", lambda: m.scroll(5, 5, True))
    # every rejected request above left no trace: the only recorded action is the one allowed click
    assert m.pointer == (639, 479) and m.log == [("click", "(639,479) left", 101)] and m.dry_runs == []


def test_mock_screenshots_are_valid_pngs_of_the_right_size_and_pixels():
    m = MockDesktopBackend()
    s = m.capture_window(101)
    assert inspect_png(s.png) == (640, 480) == (s.width, s.height) and s.window_id == 101
    # decode the pixels independently: every pixel identical, 3 bytes each
    idat = b""
    pos = 8
    while pos < len(s.png):
        n, tag = struct.unpack(">I4s", s.png[pos:pos + 8])
        if tag == b"IDAT":
            idat += s.png[pos + 8:pos + 8 + n]
        pos += 12 + n
    raw = zlib.decompress(idat)
    assert len(raw) == 480 * (1 + 640 * 3)
    row0 = raw[1:1 + 640 * 3]
    assert row0 == row0[:3] * 640 and all(raw[y * (1 + 1920)] == 0 for y in range(480))
    assert m.capture_window(101).png == s.png, "deterministic"
    assert m.capture_window(102).png != s.png
    must_raise("WINDOW_NOT_FOUND", lambda: m.capture_window(103))  # hidden
    must_raise("WINDOW_NOT_FOUND", lambda: m.capture_window(-5))


def test_capture_region_clips_to_the_screen_and_rejects_empty_or_offscreen_regions():
    m = MockDesktopBackend()
    s = m.capture_region(Rect(1270, 710, 1300, 740))
    assert (s.width, s.height) == (10, 10) and inspect_png(s.png) == (10, 10)
    must_raise("OUT_OF_BOUNDS", lambda: m.capture_region(Rect(2000, 2000, 2100, 2100)))
    must_raise("INVALID_ARGUMENT", lambda: m.capture_region(Rect(5, 5, 5, 20)))
    must_raise("INVALID_ARGUMENT", lambda: m.capture_region((0, 0, 4, 4)))


def test_window_listing_excludes_hidden_windows_and_is_a_copy():
    m = MockDesktopBackend()
    ws = m.list_windows()
    assert [w.id for w in ws] == [101, 102]
    ws.clear()
    assert len(m.list_windows()) == 2
    custom = MockDesktopBackend([WindowInfo(7, "Only", 1, Rect(0, 0, 100, 100))], Rect(0, 0, 200, 200))
    assert run_conformance(custom, exercise_live_input=True).ok


# ------------------------------------------------------------------ protocols, helpers, validators
def test_protocol_membership_matches_what_each_backend_implements():
    m, w = MockDesktopBackend(), Win32DesktopBackend(FakeApi(RAW))
    for proto in (WindowLister, ScreenCapturer, PointerController, KeyboardController, DesktopBackend):
        assert isinstance(m, proto)
    assert isinstance(w, DesktopBackend), "Win32 satisfies the shape; capabilities say what actually works"
    assert not isinstance(object(), WindowLister)
    assert m.capabilities().supports("pointer") and m.capabilities().supports("capture")
    assert w.capabilities().supports("list_windows") and not w.capabilities().supports("keyboard")
    assert not w.capabilities().supports("nonexistent")


@pytest.mark.parametrize("raw, norm", [
    ("Ctrl+S", "ctrl+s"), ("  ctrl + shift + p ", "ctrl+shift+p"), ("shift+ctrl+a", "ctrl+shift+a"),
    ("alt+F4", "alt+f4"), ("Win+D", "win+d"), ("enter", "enter"), ("5", "5"), ("alt+ctrl+shift+win+x", "ctrl+shift+alt+win+x"),
])
def test_normalize_combo_accepts_and_canonicalises(raw, norm):
    assert normalize_combo(raw) == norm


@pytest.mark.parametrize("bad", ["", "   ", "ctrl+", "+s", "ctrl+shift", "ctrl+ctrl+s", "a+b", "ctrl+nonsense", "f13", 5, None])
def test_normalize_combo_rejects_malformed_input(bad):
    must_raise("INVALID_ARGUMENT", lambda: normalize_combo(bad))


def test_text_and_point_validators():
    assert validate_text("héllo ✓") == "héllo ✓"
    for bad in ("", None, 5, "x" * 4097):
        must_raise("INVALID_ARGUMENT", lambda b=bad: validate_text(b))
    area = Rect(10, 10, 20, 20)
    validate_point(10, 10, area)
    validate_point(19, 19, area)
    for p in ((20, 15), (15, 20), (9, 15), (15, 9)):
        must_raise("OUT_OF_BOUNDS", lambda q=p: validate_point(*q, area))


def test_rect_math():
    r = Rect(0, 0, 10, 5)
    assert (r.width, r.height) == (10, 5) and r.is_valid()
    assert r.contains(0, 0) and r.contains(9, 4) and not r.contains(10, 4) and not r.contains(9, 5)
    assert r.intersect(Rect(5, 2, 20, 20)) == Rect(5, 2, 10, 5)
    assert r.intersect(Rect(10, 0, 20, 5)) is None
    assert not Rect(5, 5, 5, 9).is_valid() and not Rect(9, 9, 1, 1).is_valid()


def test_filter_windows_allow_list():
    ws = [WindowInfo(1, "Editor - a.py", 10, Rect(0, 0, 9, 9)), WindowInfo(2, "Browser", 20, Rect(0, 0, 9, 9)),
          WindowInfo(3, "Editor - b.py", 30, Rect(0, 0, 9, 9))]
    assert [w.id for w in filter_windows(ws, title_regex=r"^Editor")] == [1, 3]
    assert [w.id for w in filter_windows(ws, pids=[20, 30])] == [2, 3]
    assert [w.id for w in filter_windows(ws, title_regex="Editor", pids=[30], ids=[3])] == [3]
    assert filter_windows(ws, ids=[]) == [] and len(filter_windows(ws)) == 3


def test_png_encoder_and_inspector_reject_corruption():
    good = encode_png(3, 2, bytes(range(18)))
    assert inspect_png(good) == (3, 2)
    for bad in (good[:-5], good[:20], b"\x89PNG\r\n\x1a\n", b"GIF89a", b"", bytes([good[0] ^ 1]) + good[1:]):
        must_raise("INVALID_ARGUMENT", lambda b=bad: inspect_png(b))
    flipped = bytearray(good)
    flipped[len(good) // 2] ^= 0xFF  # corrupt the middle (inside IDAT): the CRC must catch it
    must_raise("INVALID_ARGUMENT", lambda: inspect_png(bytes(flipped)))
    # a wrong CRC alone (pixel data and structure intact) must still be rejected
    ihdr_crc_at = 8 + 8 + 13  # signature + chunk header + IHDR body
    bad_crc = bytearray(good)
    bad_crc[ihdr_crc_at] ^= 0x01
    assert inspect_png(good) == (3, 2)
    must_raise("INVALID_ARGUMENT", lambda: inspect_png(bytes(bad_crc)))
    must_raise("INVALID_ARGUMENT", lambda: encode_png(0, 1, b""))
    must_raise("INVALID_ARGUMENT", lambda: encode_png(2, 2, bytes(11)))


def test_action_result_converts_to_a_contract_tool_result_and_errors_are_apex_errors():
    r = MockDesktopBackend().click(5, 5, dry_run=True)
    tr = r.to_tool_result("call-1", "desktop.click")
    assert isinstance(tr, ToolResult) and tr.ok and tr.tool_call_id == "call-1" and "(dry-run)" in tr.output
    assert tr.metadata == {"executed": False, "dry_run": True, "window_id": None}
    err = DesktopError("OUT_OF_BOUNDS", "x")
    assert isinstance(err, ApexError) and err.recoverable and not DesktopError("UNSUPPORTED", "y").recoverable


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("PASS: mock + Win32 adapters conform; broken adapters are caught; no real input or capture was performed")
        print("APEX-041 PASS: desktop capability interface")
    raise SystemExit(rc)
