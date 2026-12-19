"""WHISP-509 acceptance: std.dom browser DOM stdlib.

Run: python tests/v04/test_whisp_509_dom.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.dom_lib import Document, Element, to_html  # noqa: E402


def sample() -> Document:
    doc = Document()
    app = doc.create_element("div", {"id": "app", "class": "wrap main"})
    ul = doc.create_element("ul", {"class": "list"})
    li1 = doc.create_element("li", {"class": "item active", "data-kind": "fruit"}, "Apple")
    li2 = doc.create_element("li", {"class": "item", "data-kind": "veg"}, "Carrot")
    li3 = doc.create_element("li", {"class": "item special"}, "Date")
    ul.append(li1, li2, li3)
    btn = doc.create_element("button", {"id": "go", "class": "btn primary"}, "Go")
    app.append(ul, btn)
    doc.append_child(app)
    return doc


def test_select_by_tag_id_class_attr():
    doc = sample()
    assert [e.text_content for e in doc.select("li")] == ["Apple", "Carrot", "Date"]
    assert doc.select_one("#go").tag == "button"
    assert [e.text_content for e in doc.select(".item")] == ["Apple", "Carrot", "Date"]
    assert [e.text_content for e in doc.select("li.active")] == ["Apple"]
    assert doc.select_one("[data-kind=veg]").text_content == "Carrot"
    assert doc.select_one('[data-kind="fruit"]').text_content == "Apple"
    assert doc.get_element_by_id("app").tag == "div"
    assert doc.select_one("#missing") is None
    assert doc.select("nosuchtag") == []


def test_select_combinators():
    doc = sample()
    assert len(doc.select("div li")) == 3            # descendant
    assert len(doc.select("div > ul")) == 1          # child
    assert doc.select("div > li") == []              # li is not a direct child
    assert [e.text_content for e in doc.select("#app .special")] == ["Date"]
    assert len(doc.select("ul > li.item")) == 3


def test_text_content_get_set():
    doc = sample()
    app = doc.get_element_by_id("app")
    assert app.text_content == "AppleCarrotDateGo"
    btn = doc.select_one("button")
    btn.set_text("Stop")
    assert btn.text_content == "Stop" and btn.children == ["Stop"]
    app.text_content = "wiped"
    assert app.children == ["wiped"] and app.element_children() == []


def test_class_and_style_helpers():
    doc = sample()
    li = doc.select_one("li.active")
    assert li.has_class("active") and li.toggle_class("active") is False
    assert not li.has_class("active")
    assert li.toggle_class("active") is True
    li.add_class("hot")
    assert li.attrs["class"] == "item active hot"
    li.remove_class("item")
    assert li.attrs["class"] == "active hot"
    doc.set_style(li, "color", "red")
    assert li.get_style("color") == "red"
    li.set_style("font-weight", "bold")
    assert li.attrs["style"] == "color: red; font-weight: bold"
    li.set_style("color", "")
    assert li.get_style("color") is None and "color" not in li.attrs["style"]


def test_click_bubbles_and_stops():
    doc = sample()
    order = []
    ul = doc.select_one("ul")
    li = doc.select("li")[0]
    doc.on_click(li, lambda ev: order.append(("li", ev.target is li)))
    doc.on("ul", "click", lambda ev: order.append(("ul", ev.current_target is ul)))
    doc.on_click("#app", lambda ev: order.append(("app", True)))
    ev = doc.click(li)
    assert order == [("li", True), ("ul", True), ("app", True)], order
    assert ev.target is li and not ev.default_prevented
    # stop_propagation halts bubbling
    order.clear()
    def stopper(e):
        order.append("li")
        e.stop_propagation()
        e.prevent_default()
    doc.on_click(li, stopper)
    ev2 = doc.click(li)
    assert order == [("li", True), "li"]  # first handler + stopper, no ul/app bubbles
    assert ev2.default_prevented is True


def test_inject_html_parses_fragment():
    doc = sample()
    box = doc.create_element("section", {"id": "box"})
    doc.append_child(box)
    doc.inject_html(box, '<p class="x">Hello <b>DOM</b></p><br>')
    assert doc.select_one("#box p.x").text_content == "Hello DOM"
    assert doc.select_one("#box b").text_content == "DOM"
    assert box.inner_html == '<p class="x">Hello <b>DOM</b></p><br>', box.inner_html
    # replacing again swaps children wholesale
    doc.inject_html("#box", "<span>only</span>")
    assert box.text_content == "only" and len(box.element_children()) == 1


def test_from_html_and_serialization_escapes():
    doc = Document.from_html('<div id="a"><p>1 &lt; 2</p><input type="text" disabled></div>')
    p = doc.select_one("p")
    assert p.text_content == "1 < 2"
    out = doc.to_html()
    assert "1 &lt; 2" in out and "<input" in out and "disabled" in out
    assert doc.select_one("input").get_attribute("type") == "text"


def test_append_remove_reparent():
    doc = sample()
    ul = doc.select_one("ul")
    li = doc.select("li")[1]
    app = doc.get_element_by_id("app")
    app.append_child(li)  # reparenting detaches from ul
    assert li.parent is app and li not in ul.element_children()
    assert li.remove() is True and li.parent is None
    assert doc.select_one("[data-kind=veg]") is None


def test_to_vnode_bridge():
    doc = sample()
    app = doc.get_element_by_id("app")
    vnode = app.to_vnode()
    assert vnode.tag == "div" and vnode.props["id"] == "app"
    assert to_html(app).startswith('<div id="app" class="wrap main">')


def test_resolve_missing_selector_raises():
    doc = sample()
    for fn in (lambda: doc.click("#ghost"),
               lambda: doc.set_style("#ghost", "color", "red"),
               lambda: doc.inject_html("#ghost", "<p>x</p>")):
        try:
            fn()
        except LookupError:
            pass
        else:
            raise AssertionError("expected LookupError for missing selector")


def test_create_element_attrs_and_text():
    doc = Document()
    el = doc.create_element("span", {"title": "t"}, text="hi")
    doc.root.append_child(el)
    assert el.text_content == "hi" and el.get_attribute("title") == "t"
    el.set_attribute("title", "u")
    assert el.get_attribute("title") == "u"
    assert el.remove_attribute("title") is True
    assert el.get_attribute("title") is None


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-509 PASS: std.dom ({len(tests)} tests) - selectors, events, inject_html")
    print("WHISP509_DOM_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
