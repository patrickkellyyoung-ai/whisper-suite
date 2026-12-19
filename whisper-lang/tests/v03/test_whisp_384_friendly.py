import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.diagnostics.friendly import translate_error


def test_friendly_errors():
    msg = translate_error("E0004", "Undefined name 'x'")
    assert "hasn't been created yet" in msg
    assert "Undefined name 'x'" in msg


if __name__ == "__main__":
    test_friendly_errors()
    print("WHISP-384_PASS")
