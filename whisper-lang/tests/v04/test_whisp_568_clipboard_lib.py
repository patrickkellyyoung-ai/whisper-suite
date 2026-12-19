import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.clipboard_lib import ClipboardBackend


def test_clipboard_lib():
    cb = ClipboardBackend(use_os=False)
    cb.write("hello whisper")
    assert cb.read() == "hello whisper"


if __name__ == "__main__":
    test_clipboard_lib()
    print("WHISP-568_PASS")
