"""APEX desktop window (pywebview) with dark titlebar and tray control (APEX2-105).

Three parts, kept separate so the logic can be tested without a display:

* ``WindowConfig`` - title, size and position, clamped onto the work area so
  the window can never open off-screen.
* ``dark_titlebar`` - sets the Windows immersive dark-mode attribute on the
  native window handle through an injected DWM setter. On non-Windows hosts it
  reports that it did nothing instead of pretending to succeed.
* ``TrayMenu`` / ``DesktopShell`` - the tray menu model and the show / hide /
  quit state machine. The shell drives a window object exposing ``show``,
  ``hide`` and ``destroy``; ``launch()`` builds a real pywebview window and is
  the only place that imports ``webview``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Callable, Mapping

DWMWA_USE_IMMERSIVE_DARK_MODE = 20  # Windows 10 20H1+ / Windows 11
MIN_WIDTH, MIN_HEIGHT = 480, 360


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class WindowConfig:
    title: str = "Whisper APEX"
    width: int = 1280
    height: int = 800
    x: int | None = None
    y: int | None = None
    dark_titlebar: bool = True

    def fit_to(self, work_area: Rect) -> "WindowConfig":
        """Clamp size to the work area and keep the window fully on screen."""
        width = max(MIN_WIDTH, min(self.width, work_area.width))
        height = max(MIN_HEIGHT, min(self.height, work_area.height))
        if self.x is None or self.y is None:
            x = work_area.x + (work_area.width - width) // 2
            y = work_area.y + (work_area.height - height) // 2
        else:
            x = min(max(self.x, work_area.x), work_area.x + work_area.width - width)
            y = min(max(self.y, work_area.y), work_area.y + work_area.height - height)
        return WindowConfig(self.title, width, height, x, y, self.dark_titlebar)


DwmSetter = Callable[[int, int, int], int]  # (hwnd, attribute, value) -> HRESULT


def dark_titlebar(hwnd: int, enabled: bool, set_attribute: DwmSetter | None = None,
                  platform: str | None = None) -> bool:
    """Request a dark titlebar. Returns True only if the native call succeeded."""
    if (platform or sys.platform) != "win32":
        return False
    if set_attribute is None:
        return False
    if not isinstance(hwnd, int) or hwnd <= 0:
        raise ValueError("hwnd must be a positive window handle")
    value = 1 if enabled else 0
    hresult = set_attribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, value)
    return hresult == 0  # S_OK


@dataclass(frozen=True)
class MenuItem:
    item_id: str
    label: str


TRAY_MENU: tuple[MenuItem, ...] = (
    MenuItem("show", "Show APEX"),
    MenuItem("hide", "Hide to tray"),
    MenuItem("quit", "Quit"),
)


class TrayMenu:
    def __init__(self, items: tuple[MenuItem, ...] = TRAY_MENU) -> None:
        ids = [i.item_id for i in items]
        if len(set(ids)) != len(ids):
            raise ValueError("tray menu item ids must be unique")
        self._items = {i.item_id: i for i in items}
        self._order = tuple(ids)

    def items(self) -> tuple[MenuItem, ...]:
        return tuple(self._items[i] for i in self._order)

    def label(self, item_id: str) -> str:
        if item_id not in self._items:
            raise KeyError(f"no tray item {item_id!r}")
        return self._items[item_id].label


class DesktopShell:
    """Show / hide / quit state machine over an injected window."""

    def __init__(self, window: Any, menu: TrayMenu | None = None) -> None:
        self._window = window
        self.menu = menu or TrayMenu()
        self.visible = False
        self.running = True

    def handle(self, item_id: str) -> str:
        if not self.running:
            raise RuntimeError("shell has already quit")
        if item_id == "show":
            self._window.show()
            self.visible = True
        elif item_id == "hide":
            self._window.hide()
            self.visible = False
        elif item_id == "quit":
            self._window.destroy()
            self.visible = False
            self.running = False
        else:
            raise KeyError(f"unknown tray action {item_id!r}")
        return item_id

    def on_window_closed(self) -> None:
        """Closing the window hides it to the tray rather than quitting."""
        if self.running:
            self._window.hide()
            self.visible = False


def launch(config: WindowConfig, url: str, work_area: Rect | None = None,
           webview_module: Any = None) -> Any:
    """Create the real pywebview window. Imports ``webview`` only here."""
    if webview_module is None:
        import webview as webview_module  # noqa: PLC0415 - deferred on purpose
    cfg = config.fit_to(work_area or Rect(0, 0, 1920, 1080))
    return webview_module.create_window(
        cfg.title, url, width=cfg.width, height=cfg.height, x=cfg.x, y=cfg.y,
    )


def describe(config: WindowConfig) -> Mapping[str, Any]:
    return {"title": config.title, "size": (config.width, config.height),
            "position": (config.x, config.y), "dark_titlebar": config.dark_titlebar}
