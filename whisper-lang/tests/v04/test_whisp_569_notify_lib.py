import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.notify_lib import Notifier


def test_notify_lib():
    n = Notifier()
    note = n.send("Build Done", "0 errors", urgency="normal")
    assert note.title == "Build Done"
    assert len(n.history) == 1


if __name__ == "__main__":
    test_notify_lib()
    print("WHISP-569_PASS")
