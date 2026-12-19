import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.vision import build_vision_payload, vision


def test_ai_vision():
    with tempfile.TemporaryDirectory() as tmp:
        img = Path(tmp) / "sample.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        payload = build_vision_payload(img, "describe")
        assert payload["mime_type"] == "image/png"
        assert payload["bytes"] == 16
        out = vision(img, "describe", handler=lambda p: f"seen:{p['mime_type']}")
        assert out == "seen:image/png"


if __name__ == "__main__":
    test_ai_vision()
    print("WHISP-357_PASS")
