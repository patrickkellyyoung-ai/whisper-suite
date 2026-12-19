import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.tray import SystemTrayApp


def test_system_tray():
    called = []
    tray = SystemTrayApp("WhisperApp", tooltip="Running")
    tray.add_menu_item("Open", lambda: called.append("open"))
    tray.minimize_to_tray()
    assert tray.minimized_to_tray is True
    assert tray.trigger("Open") is True
    assert called == ["open"]
    tray.restore_from_tray()
    assert tray.minimized_to_tray is False


if __name__ == "__main__":
    test_system_tray()
    print("WHISP-556_PASS")
