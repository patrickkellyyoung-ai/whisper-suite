import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.error_overlay import render_error_overlay


def test_error_overlay():
    overlay = render_error_overlay("app.wh", 14, "E0004", "Undefined name 'x'", "return x")
    assert 'id="wh-error-overlay"' in overlay
    assert "Whisper Error [E0004]" in overlay
    assert "app.wh:14" in overlay
    assert "return x" in overlay


if __name__ == "__main__":
    test_error_overlay()
    print("WHISP-497_PASS")
