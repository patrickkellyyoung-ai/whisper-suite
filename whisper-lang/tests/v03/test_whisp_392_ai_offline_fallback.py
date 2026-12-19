import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.ai_offline_fallback import get_offline_fallback


def test_offline_fallback():
    msg = get_offline_fallback("explain", "main.wh")
    assert "Offline mode" in msg and "main.wh" in msg
    assert "Offline mode" in get_offline_fallback("unknown")


if __name__ == "__main__":
    test_offline_fallback()
    print("WHISP-392_PASS")
