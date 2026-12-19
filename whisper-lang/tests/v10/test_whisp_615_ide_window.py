import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.ide_window import build_ide_window_cmd


def test_ide_window_cmd():
    cmd = build_ide_window_cmd(port=9258, width=1280, height=860)
    assert "--app=http://127.0.0.1:9258/ide/index.html" in cmd
    assert "--window-size=1280,860" in cmd


if __name__ == "__main__":
    test_ide_window_cmd()
    print("WHISP-615_PASS")
