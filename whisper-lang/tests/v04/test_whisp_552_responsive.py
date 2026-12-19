import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.responsive import emit_responsive_css, resolve_breakpoint


def test_responsive_breakpoints():
    assert resolve_breakpoint(375) == "mobile"
    assert resolve_breakpoint(800) == "tablet"
    assert resolve_breakpoint(1100) == "desktop"
    assert resolve_breakpoint(1440) == "wide"

    css = emit_responsive_css()
    assert "@media (max-width: 640px)" in css
    assert "@media (min-width: 1024px)" in css


if __name__ == "__main__":
    test_responsive_breakpoints()
    print("WHISP-552_PASS")
