"""WHISP-536 acceptance: std.ui component tree & virtual-DOM reconciler.

Run: python tests/v04/test_whisp_536_ui_core.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.core import (  # noqa: E402
    Renderer, apply_patches, diff, h, render_html,
)


def kinds(patches):
    return [p.kind for p in patches]


def assert_roundtrip(old, new):
    patches = diff(old, new)
    applied = apply_patches(old, patches)
    assert applied == new, (patches, applied, new)
    return patches


def test_render_elements_text_and_escaping():
    tree = h("div", {"className": "card"}, h("p", None, "a < b & c"), "tail")
    out = render_html(tree)
    assert out == '<div class="card"><p>a &lt; b &amp; c</p>tail</div>', out
    assert render_html(h("a", {"href": 'x"y'}, "go")) == \
        '<a href="x&quot;y">go</a>'


def test_render_attrs_void_bool_style():
    assert render_html(h("input", {"type": "text", "disabled": True,
                                   "hidden": False, "value": 3})) == \
        '<input type="text" disabled value="3">'
    out = render_html(h("div", {"style": {"color": "red", "font-weight": "bold"}}))
    assert 'style="color: red; font-weight: bold"' in out
    assert render_html(h("br")) == "<br>"
    assert render_html(h("label", {"htmlFor": "in1"}, "Name")) == \
        '<label for="in1">Name</label>'
    # event handlers (callables) are not rendered as attributes
    assert "onclick" not in render_html(h("button", {"on_click": lambda e: None}, "x"))


def test_components_resolve_recursively():
    def Greeting(props):
        return h("span", {"className": "hi"}, "Hello ", props["name"], "!")

    def Page(props):
        return h("main", None, h(Greeting, {"name": "Ada"}))

    assert render_html(h(Page)) == \
        '<main><span class="hi">Hello Ada!</span></main>'
    # children passed through props
    def Wrapper(props):
        return h("section", {"className": "wrap"}, props["children"])

    assert render_html(h(Wrapper, None, h("p", None, "inner"))) == \
        '<section class="wrap"><p>inner</p></section>'


def test_diff_props_and_text():
    old = h("div", {"className": "a", "id": "x"}, "hello")
    new = h("div", {"className": "b", "title": "t"}, "world")
    patches = assert_roundtrip(old, new)
    assert kinds(patches) == ["props", "text"], patches
    prop_patch = patches[0]
    assert prop_patch.set_props == {"className": "b", "title": "t"}
    assert prop_patch.unset_props == ("id",)
    assert patches[1].path == (0,) and patches[1].new_node == "world"


def test_diff_replace_on_tag_change():
    old = h("div", None, h("span", None, "x"))
    new = h("div", None, h("p", None, "x"))
    patches = assert_roundtrip(old, new)
    assert kinds(patches) == ["replace"] and patches[0].path == (0,)


def test_diff_insert_remove_unkeyed():
    old = h("ul", None, h("li", None, "a"), h("li", None, "b"))
    new = h("ul", None, h("li", None, "a"))
    patches = assert_roundtrip(old, new)
    assert kinds(patches) == ["remove"] and patches[0].index == 1
    patches = assert_roundtrip(new, old)
    assert kinds(patches) == ["insert"] and patches[0].index == 1


def test_diff_nested_change_path():
    old = h("div", None, h("section", None, h("p", None, "deep")))
    new = h("div", None, h("section", None, h("p", None, "deeper")))
    patches = assert_roundtrip(old, new)
    assert [(p.kind, p.path) for p in patches] == [("text", (0, 0, 0))]


def test_keyed_reorder_uses_moves():
    old = h("ul", None,
            h("li", {"key": "a"}, "one"),
            h("li", {"key": "b"}, "two"),
            h("li", {"key": "c"}, "three"))
    new = h("ul", None,
            h("li", {"key": "c"}, "three"),
            h("li", {"key": "a"}, "one"),
            h("li", {"key": "b"}, "TWO"))
    patches = assert_roundtrip(old, new)
    assert "move" in kinds(patches), patches
    # the text edit lands on b at its NEW index 2
    text_patch = [p for p in patches if p.kind == "text"][0]
    assert text_patch.path == (2, 0)
    # no replaces: keyed identity preserved
    assert "replace" not in kinds(patches)


def test_keyed_insert_remove_and_full_reversal():
    old = h("ul", None, h("li", {"key": "a"}, "1"), h("li", {"key": "b"}, "2"))
    new = h("ul", None, h("li", {"key": "b"}, "2"), h("li", {"key": "x"}, "9"),
            h("li", {"key": "a"}, "1"))
    patches = assert_roundtrip(old, new)
    assert "insert" in kinds(patches) and "move" in kinds(patches)
    # full reversal of five keyed children
    items = [h("li", {"key": k}, k) for k in "abcde"]
    rev = list(reversed(items))
    assert_roundtrip(h("ul", None, *items), h("ul", None, *rev))
    # removing the middle keyed child
    smaller = h("ul", None, items[0], items[1], items[3], items[4])
    p2 = assert_roundtrip(h("ul", None, *items), smaller)
    assert "remove" in kinds(p2)


def test_key_change_is_not_a_props_update():
    old = h("li", {"key": "a"}, "x")
    new = h("li", {"key": "b"}, "x")
    patches = diff(old, new)
    assert kinds(patches) == ["replace"]


def test_duplicate_text_children_roundtrip():
    old = h("div", None, "same", "same", h("span", None, "same"))
    new = h("div", None, "same", h("span", None, "same"), "changed")
    assert_roundtrip(old, new)


def test_renderer_incremental_renders():
    r = Renderer()
    p1 = r.render(h("div", {"className": "one"}, "v1"))
    assert kinds(p1) == ["replace"]
    assert r.html() == '<div class="one">v1</div>'
    p2 = r.render(h("div", {"className": "two"}, "v2",
                    h("em", None, "!")))
    assert r.tree == h("div", {"className": "two"}, "v2", h("em", None, "!"))
    assert r.html() == '<div class="two">v2<em>!</em></div>'
    p3 = r.render(r.tree)
    assert p3 == []  # identical tree -> no patches


def test_numbers_and_nested_lists_flattened():
    tree = h("p", None, [1, 2, [3]], "x", None, True)
    assert tree.children == ("1", "2", "3", "x"), tree.children
    assert render_html(tree) == "<p>123x</p>"


def test_apply_patches_does_not_mutate_old():
    old = h("div", {"className": "a"}, "x")
    new = h("div", {"className": "b"}, "y", h("i", None, "z"))
    apply_patches(old, diff(old, new))
    assert old == h("div", {"className": "a"}, "x")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-536 PASS: std.ui core ({len(tests)} tests) - render + keyed reconciler "
          "round-trips")
    print("WHISP536_UI_CORE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
