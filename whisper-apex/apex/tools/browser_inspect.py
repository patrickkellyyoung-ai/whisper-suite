"""Browser page & DOM inspector for Whisper APEX."""
from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any


@dataclass
class DomInspection:
    """Structured DOM inspection result."""

    title: str = ""
    visible_text: str = ""
    links: list[dict[str, str]] = field(default_factory=list)
    inputs: list[dict[str, str]] = field(default_factory=list)
    buttons: list[dict[str, str]] = field(default_factory=list)
    selectors: list[str] = field(default_factory=list)


class _DomParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_title = False
        self.skip_depth = 0
        self.in_button = False
        self.in_link = False
        self.current_link: dict[str, str] = {}
        self.current_btn: dict[str, str] = {}
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.links: list[dict[str, str]] = []
        self.inputs: list[dict[str, str]] = []
        self.buttons: list[dict[str, str]] = []
        self.selectors: list[str] = []

    def _record_selector(self, tag: str, attr_map: dict[str, str]) -> str:
        if "id" in attr_map and attr_map["id"]:
            sel = f"#{attr_map['id']}"
        elif "aria-label" in attr_map and attr_map["aria-label"]:
            sel = f"{tag}[aria-label='{attr_map['aria-label']}']"
        elif "name" in attr_map and attr_map["name"]:
            sel = f"{tag}[name='{attr_map['name']}']"
        else:
            sel = tag
        if sel not in self.selectors:
            self.selectors.append(sel)
        return sel

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        t = tag.lower()
        if t in ("script", "style"):
            self.skip_depth += 1
            return
        if t == "title":
            self.in_title = True
        elif t == "a":
            self.in_link = True
            sel = self._record_selector("a", attr_map)
            self.current_link = {"href": attr_map.get("href", ""), "text": "", "selector": sel}
        elif t == "input":
            sel = self._record_selector("input", attr_map)
            self.inputs.append({
                "type": attr_map.get("type", "text"),
                "name": attr_map.get("name", ""),
                "id": attr_map.get("id", ""),
                "aria_label": attr_map.get("aria-label", ""),
                "selector": sel,
            })
        elif t == "button":
            self.in_button = True
            sel = self._record_selector("button", attr_map)
            self.current_btn = {"id": attr_map.get("id", ""), "text": "", "selector": sel}

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style") and self.skip_depth > 0:
            self.skip_depth -= 1
        elif t == "title":
            self.in_title = False
        elif t == "a" and self.in_link:
            self.links.append(self.current_link)
            self.in_link = False
        elif t == "button" and self.in_button:
            self.buttons.append(self.current_btn)
            self.in_button = False

    def handle_data(self, data: str) -> None:
        if self.skip_depth > 0:
            return
        stripped = data.strip()
        if self.in_title:
            self.title_parts.append(stripped)
        if stripped:
            self.text_parts.append(stripped)
        if self.in_link and stripped:
            self.current_link["text"] = (self.current_link["text"] + " " + stripped).strip()
        if self.in_button and stripped:
            self.current_btn["text"] = (self.current_btn["text"] + " " + stripped).strip()


def inspect_html(html: str) -> DomInspection:
    """Parse HTML and extract title, visible text, links, inputs, buttons, and selectors."""
    parser = _DomParser()
    parser.feed(html)
    parser.close()
    return DomInspection(
        title=" ".join(parser.title_parts).strip(),
        visible_text=" ".join(parser.text_parts).strip(),
        links=parser.links,
        inputs=parser.inputs,
        buttons=parser.buttons,
        selectors=parser.selectors,
    )


def main() -> int:
    sample = (
        "<html><head><title>APEX Test</title></head><body>"
        "<a href='/home' id='home-link'>Home</a>"
        "<input id='q' name='query' type='text' aria-label='Search'/>"
        "<button id='go'>Submit</button>"
        "</body></html>"
    )
    dom = inspect_html(sample)
    assert dom.title == "APEX Test"
    assert len(dom.links) == 1 and dom.links[0]["selector"] == "#home-link"
    assert len(dom.inputs) == 1 and dom.inputs[0]["selector"] == "#q"
    assert len(dom.buttons) == 1 and dom.buttons[0]["text"] == "Submit"
    print("APEX_037_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
