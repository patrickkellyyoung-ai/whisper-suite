import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.desktop_launch import build_window_command


def test_desktop_launch_command():
    cmd = build_window_command("http://127.0.0.1:8080", width=1280, height=800, browser_exe="msedge.exe")
    assert cmd[0] == "msedge.exe"
    assert "--app=http://127.0.0.1:8080" in cmd
    assert "--window-size=1280,800" in cmd


if __name__ == "__main__":
    test_desktop_launch_command()
    print("WHISP-495_PASS")
