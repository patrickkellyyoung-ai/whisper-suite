"""Tests for the APEX desktop window and tray logic (APEX2-105)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import desktop_tray as dt  # noqa: E402

WORK = dt.Rect(0, 0, 1920, 1040)


class FakeWindow:
    def __init__(self):
        self.calls = []

    def show(self):
        self.calls.append("show")

    def hide(self):
        self.calls.append("hide")

    def destroy(self):
        self.calls.append("destroy")


class FakeWebview:
    def __init__(self):
        self.created = None

    def create_window(self, title, url, **kwargs):
        self.created = (title, url, kwargs)
        return FakeWindow()


# ---- WindowConfig ----------------------------------------------------------

def test_default_config_is_dark_titlebar():
    assert dt.WindowConfig().dark_titlebar is True


def test_fit_centres_when_no_position():
    cfg = dt.WindowConfig(width=800, height=600).fit_to(WORK)
    assert cfg.x == (1920 - 800) // 2
    assert cfg.y == (1040 - 600) // 2


def test_fit_clamps_oversized_window_to_work_area():
    cfg = dt.WindowConfig(width=5000, height=5000).fit_to(WORK)
    assert cfg.width == 1920
    assert cfg.height == 1040


def test_fit_enforces_minimum_size():
    cfg = dt.WindowConfig(width=10, height=10).fit_to(WORK)
    assert cfg.width == dt.MIN_WIDTH
    assert cfg.height == dt.MIN_HEIGHT


def test_fit_pulls_offscreen_position_back_on_screen():
    cfg = dt.WindowConfig(width=800, height=600, x=5000, y=-300).fit_to(WORK)
    assert cfg.x == 1920 - 800
    assert cfg.y == 0


def test_fit_keeps_valid_position():
    cfg = dt.WindowConfig(width=800, height=600, x=100, y=50).fit_to(WORK)
    assert (cfg.x, cfg.y) == (100, 50)


def test_fit_respects_work_area_origin():
    area = dt.Rect(1920, 0, 1280, 1000)  # second monitor
    cfg = dt.WindowConfig(width=800, height=600).fit_to(area)
    assert cfg.x >= 1920


def test_fit_preserves_title_and_dark_flag():
    cfg = dt.WindowConfig(title="Studio", dark_titlebar=False).fit_to(WORK)
    assert cfg.title == "Studio"
    assert cfg.dark_titlebar is False


# ---- dark_titlebar ---------------------------------------------------------

def test_dark_titlebar_sets_attribute_on_windows():
    seen = []

    def setter(hwnd, attr, value):
        seen.append((hwnd, attr, value))
        return 0

    assert dt.dark_titlebar(4242, True, setter, platform="win32") is True
    assert seen == [(4242, dt.DWMWA_USE_IMMERSIVE_DARK_MODE, 1)]


def test_dark_titlebar_can_turn_off():
    seen = []
    dt.dark_titlebar(4242, False, lambda h, a, v: seen.append(v) or 0, platform="win32")
    assert seen == [0]


def test_dark_titlebar_reports_failure_hresult():
    assert dt.dark_titlebar(4242, True, lambda h, a, v: -2147467259, platform="win32") is False


def test_dark_titlebar_noop_off_windows():
    called = []
    assert dt.dark_titlebar(4242, True, lambda *a: called.append(a) or 0,
                            platform="linux") is False
    assert called == []


def test_dark_titlebar_without_setter_is_false():
    assert dt.dark_titlebar(4242, True, None, platform="win32") is False


def test_dark_titlebar_rejects_bad_handle():
    with pytest.raises(ValueError):
        dt.dark_titlebar(0, True, lambda *a: 0, platform="win32")


# ---- TrayMenu --------------------------------------------------------------

def test_tray_menu_has_show_hide_quit_in_order():
    ids = [i.item_id for i in dt.TrayMenu().items()]
    assert ids == ["show", "hide", "quit"]


def test_tray_label_lookup():
    assert dt.TrayMenu().label("quit") == "Quit"


def test_tray_label_unknown_raises():
    with pytest.raises(KeyError):
        dt.TrayMenu().label("explode")


def test_tray_rejects_duplicate_ids():
    with pytest.raises(ValueError):
        dt.TrayMenu((dt.MenuItem("a", "A"), dt.MenuItem("a", "B")))


# ---- DesktopShell ----------------------------------------------------------

def test_show_makes_window_visible():
    win = FakeWindow()
    shell = dt.DesktopShell(win)
    shell.handle("show")
    assert win.calls == ["show"]
    assert shell.visible is True


def test_hide_hides_window():
    win = FakeWindow()
    shell = dt.DesktopShell(win)
    shell.handle("show")
    shell.handle("hide")
    assert win.calls == ["show", "hide"]
    assert shell.visible is False


def test_quit_destroys_and_stops():
    win = FakeWindow()
    shell = dt.DesktopShell(win)
    shell.handle("quit")
    assert win.calls == ["destroy"]
    assert shell.running is False


def test_actions_after_quit_are_refused():
    shell = dt.DesktopShell(FakeWindow())
    shell.handle("quit")
    with pytest.raises(RuntimeError):
        shell.handle("show")


def test_unknown_tray_action_rejected():
    shell = dt.DesktopShell(FakeWindow())
    with pytest.raises(KeyError):
        shell.handle("nuke")


def test_closing_window_hides_to_tray_not_quit():
    win = FakeWindow()
    shell = dt.DesktopShell(win)
    shell.handle("show")
    shell.on_window_closed()
    assert win.calls == ["show", "hide"]
    assert shell.running is True
    assert shell.visible is False


def test_close_after_quit_does_nothing():
    win = FakeWindow()
    shell = dt.DesktopShell(win)
    shell.handle("quit")
    shell.on_window_closed()
    assert win.calls == ["destroy"]


# ---- launch ----------------------------------------------------------------

def test_launch_passes_fitted_geometry_to_webview():
    wv = FakeWebview()
    dt.launch(dt.WindowConfig(title="APEX", width=9999, height=9999),
              "http://127.0.0.1:8899", work_area=WORK, webview_module=wv)
    title, url, kwargs = wv.created
    assert title == "APEX"
    assert url == "http://127.0.0.1:8899"
    assert kwargs["width"] == 1920
    assert kwargs["height"] == 1040


def test_launch_returns_window_object():
    win = dt.launch(dt.WindowConfig(), "http://x", work_area=WORK,
                    webview_module=FakeWebview())
    assert isinstance(win, FakeWindow)


def test_describe_reports_config():
    info = dt.describe(dt.WindowConfig(title="A", width=640, height=480, x=1, y=2))
    assert info == {"title": "A", "size": (640, 480), "position": (1, 2),
                    "dark_titlebar": True}


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-105-R2 PASS")
    raise SystemExit(code)
