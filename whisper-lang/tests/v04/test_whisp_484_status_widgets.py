import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.status_widgets import render_log_box, render_progress, render_spinner


def test_status_widgets():
    p = render_progress(50, 100, "Build")
    assert "Build (50%)" in p and 'value="50.00"' in p

    s = render_spinner("Compiling...", active=True)
    assert 'class="wh-spinner active"' in s and "Compiling..." in s

    lb = render_log_box(["line1", "<script>alert(1)</script>"])
    assert "line1" in lb and "&lt;script&gt;" in lb


if __name__ == "__main__":
    test_status_widgets()
    print("WHISP-484_PASS")
