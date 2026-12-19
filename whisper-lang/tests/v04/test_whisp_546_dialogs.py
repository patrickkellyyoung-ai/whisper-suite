import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.dialogs import ui_confirm, ui_toast


def test_dialogs():
    t = ui_toast("Saved!", level="success", duration_ms=2000)
    assert "wh-toast-success" in t and "Saved!" in t and 'data-duration="2000"' in t

    c = ui_confirm("Delete?", "Are you sure?", confirm_label="Yes", cancel_label="No")
    assert "<dialog" in c and "Delete?" in c and "Yes" in c and "No" in c


if __name__ == "__main__":
    test_dialogs()
    print("WHISP-546_PASS")
