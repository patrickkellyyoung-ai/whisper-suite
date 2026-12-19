import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.data_views import ui_badge, ui_kpi, ui_markdown, ui_table, ui_tree


def test_data_views():
    tbl = ui_table(["Name", "Score"], [["Alice", 95]])
    assert "<table" in tbl and "<td>Alice</td>" in tbl

    tree = ui_tree({"label": "root", "children": [{"label": "leaf"}]})
    assert "<details open>" in tree and "<li>leaf</li>" in tree

    assert "wh-badge-ok" in ui_badge("PASS", "ok")
    assert "wh-kpi-value" in ui_kpi("Users", 1200, "+5%")
    assert "<h1>Title</h1>" in ui_markdown("# Title\nBody")


if __name__ == "__main__":
    test_data_views()
    print("WHISP-541_PASS")
