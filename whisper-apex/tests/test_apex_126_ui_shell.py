"""APEX-126: Test APEX Desktop-style application shell at ui/index.html."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML = ROOT / "ui" / "index.html"


class _IdCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for k, v in attrs:
            if k == "id" and v:
                self.ids.add(v)


def test_ui_shell_structure() -> None:
    assert INDEX_HTML.exists(), f"Missing {INDEX_HTML}"
    html = INDEX_HTML.read_text(encoding="utf-8")
    parser = _IdCollector()
    parser.feed(html)

    required_ids = {
        "apex-topbar",
        "apex-status",
        "apex-sidebar",
        "apex-session-list",
        "apex-main",
        "apex-timeline",
        "apex-composer",
        "apex-prompt",
        "apex-inspector",
        "apex-inspector-body",
    }
    missing = required_ids - parser.ids
    assert not missing, f"Missing required shell IDs: {missing}"


if __name__ == "__main__":
    test_ui_shell_structure()
    print("APEX-126 PASS: ui/index.html Desktop-style application shell verified.")
