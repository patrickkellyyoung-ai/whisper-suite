"""Acceptance test for WHISP-472: Declarative page layout."""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from whisper_lang.web.layout import PageLayout, markdown, title  # noqa: E402


def test_declarative_layout_renders_html_and_tree() -> None:
    page = PageLayout("Dashboard")
    page.title("Whisper Studio <Live>")
    page.markdown("## Metrics\nAll systems nominal.")

    left, right = page.columns(2)
    left.add(markdown("Left column"))
    right.add(title("Right", level=3))

    tab_a, tab_b = page.tabs(["Overview", "Logs"])
    tab_a.add(markdown("Overview body"))
    tab_b.add(markdown("Logs body"))

    tree = page.to_tree()
    assert tree["kind"] == "page"
    assert len(tree["children"]) == 4

    rendered = page.render_html()
    assert "<h1 class=\"wh-title\">Whisper Studio &lt;Live&gt;</h1>" in rendered
    assert "<h2>Metrics</h2><p>All systems nominal.</p>" in rendered
    assert 'data-count="2"' in rendered
    assert 'data-label="Overview"' in rendered
    assert 'data-label="Logs"' in rendered


if __name__ == "__main__":
    test_declarative_layout_renders_html_and_tree()
    print("WHISP-472 PASS: declarative page layout verified.")