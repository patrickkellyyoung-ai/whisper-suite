"""WHISP-556: System-tray & background minimize helper for desktop `std.ui` apps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List


@dataclass
class TrayMenuItem:
    label: str
    action: Callable[[], None]


@dataclass
class SystemTrayApp:
    title: str
    tooltip: str = ""
    minimized_to_tray: bool = False
    menu: List[TrayMenuItem] = field(default_factory=list)

    def add_menu_item(self, label: str, action: Callable[[], None]) -> None:
        self.menu.append(TrayMenuItem(label=label, action=action))

    def minimize_to_tray(self) -> None:
        self.minimized_to_tray = True

    def restore_from_tray(self) -> None:
        self.minimized_to_tray = False

    def trigger(self, label: str) -> bool:
        for item in self.menu:
            if item.label == label:
                item.action()
                return True
        return False

    def describe(self) -> Dict[str, object]:
        return {
            "title": self.title,
            "tooltip": self.tooltip,
            "minimized_to_tray": self.minimized_to_tray,
            "menu_labels": [m.label for m in self.menu],
        }
