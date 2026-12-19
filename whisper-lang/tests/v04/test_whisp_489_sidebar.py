import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.sidebar import SidebarItem, render_sidebar


def test_sidebar():
    html_out = render_sidebar(
        "Menu",
        [SidebarItem("Home", "/", active=True), SidebarItem("Settings", "/settings")],
        collapsed=True,
    )
    assert 'class="wh-sidebar collapsed"' in html_out
    assert 'class="active"' in html_out
    assert "Settings" in html_out


if __name__ == "__main__":
    test_sidebar()
    print("WHISP-489_PASS")
