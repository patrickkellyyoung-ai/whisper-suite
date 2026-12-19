import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.terminal_pane import TerminalPane


def test_terminal_pane():
    term = TerminalPane(max_lines=3)
    term.write("l1\nl2\nl3\nl4")
    assert term.lines == ["l2", "l3", "l4"]
    rendered = term.render("Build Log")
    assert "Build Log" in rendered and "l4" in rendered


if __name__ == "__main__":
    test_terminal_pane()
    print("WHISP-549_PASS")
