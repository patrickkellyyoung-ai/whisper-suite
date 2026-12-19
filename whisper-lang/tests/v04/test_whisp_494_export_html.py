import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.export_html import export_static_html, write_static_snapshot


def test_export_static_html():
    doc = export_static_html("Demo App", "<h1>Hello</h1>", {"count": 3})
    assert "<!DOCTYPE html>" in doc
    assert "<title>Demo App</title>" in doc
    assert '"count": 3' in doc

    with tempfile.TemporaryDirectory() as tmp:
        out = write_static_snapshot(Path(tmp) / "snapshot.html", "Demo", "<p>Hi</p>")
        assert out.exists() and "<p>Hi</p>" in out.read_text(encoding="utf-8")


if __name__ == "__main__":
    test_export_static_html()
    print("WHISP-494_PASS")
