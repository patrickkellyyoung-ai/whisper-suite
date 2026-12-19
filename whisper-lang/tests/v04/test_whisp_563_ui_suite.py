"""WHISP-563: `std.ui` component & reactivity test suite.

Exercises the real std.ui stack:

* Components: h()/VNode construction, text flattening, function components,
  children-through-props, keyed nodes.
* Rendering: render_html escaping, attributes (bool/void/style/className),
  component resolution, VOID_TAGS.
* Reactivity: Renderer incremental renders return patches and keep the tree in
  sync; diff/apply_patches round-trip across prop/text/insert/remove/move edits;
  identical-tree renders are a no-op; keyed reorders use moves not replaces.
* Reactive session state (web.state_sync.ReactiveSessionState): set() emits
  `event: dom-diff` SSE frames with add/replace ops, subscribers all receive,
  snapshot reflects state, get() defaults.
* Integration: a reactive session state drives a Renderer - mutating state
  produces a patch that, applied, yields the new rendered tree.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_563_ui_suite.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.core import (  # noqa: E402
    Renderer, VNode, apply_patches, diff, h, render_html, text,
)
from whisper_lang.web.state_sync import ReactiveSessionState  # noqa: E402


def _kinds(patches):
    return [p.kind for p in patches]


def _roundtrip(old, new):
    patches = diff(old, new)
    applied = apply_patches(old, patches)
    assert applied == new, (patches, applied, new)
    return patches


# --------------------------------------------------------------------------
# components
# --------------------------------------------------------------------------
def test_component_construction_and_flattening():
    tree = h("p", None, [1, 2, [3]], "x", None, True)
    assert tree.children == ("1", "2", "3", "x"), tree.children
    assert isinstance(tree, VNode) and tree.tag == "p"
    assert render_html(tree) == "<p>123x</p>"
    assert text(42) == "42"


def test_component_keyed_nodes():
    a = h("li", {"key": "a"}, "one")
    b = h("li", {"key": "b"}, "two")
    assert a.key == "a" and b.key == "b"
    # key may ride in props
    c = h("li", {"key": "c"}, "three")
    assert c.key == "c" and "key" not in c.props


def test_component_function_components():
    def Greeting(props):
        return h("span", {"className": "hi"}, "Hello ", props["name"], "!")

    def Page(props):
        return h("main", None, h(Greeting, {"name": "Ada"}))

    assert render_html(h(Page)) == '<main><span class="hi">Hello Ada!</span></main>'

    def Wrapper(props):
        return h("section", {"className": "wrap"}, props["children"])

    assert render_html(h(Wrapper, None, h("p", None, "inner"))) == \
        '<section class="wrap"><p>inner</p></section>'


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def test_render_escaping_and_attrs():
    assert render_html(h("div", {"className": "card"}, h("p", None, "a < b & c"), "t")) == \
        '<div class="card"><p>a &lt; b &amp; c</p>t</div>'
    assert render_html(h("a", {"href": 'x"y'}, "go")) == '<a href="x&quot;y">go</a>'
    assert render_html(h("input", {"type": "text", "disabled": True,
                                   "hidden": False, "value": 3})) == \
        '<input type="text" disabled value="3">'
    assert render_html(h("br")) == "<br>"
    assert render_html(h("label", {"htmlFor": "in1"}, "Name")) == \
        '<label for="in1">Name</label>'
    assert "onclick" not in render_html(h("button", {"on_click": lambda e: None}, "x"))


def test_render_style_dict():
    out = render_html(h("div", {"style": {"color": "red", "font-weight": "bold"}}))
    assert 'style="color: red; font-weight: bold"' in out


# --------------------------------------------------------------------------
# reactivity: Renderer + diff/apply_patches
# --------------------------------------------------------------------------
def test_renderer_incremental_renders():
    r = Renderer()
    assert _kinds(r.render(h("div", {"className": "one"}, "v1"))) == ["replace"]
    assert r.html() == '<div class="one">v1</div>'
    r.render(h("div", {"className": "two"}, "v2", h("em", None, "!")))
    assert r.tree == h("div", {"className": "two"}, "v2", h("em", None, "!"))
    assert r.html() == '<div class="two">v2<em>!</em></div>'
    assert r.render(r.tree) == []  # identical tree -> no patches


def test_diff_props_text_replace():
    old = h("div", {"className": "a", "id": "x"}, "hello")
    new = h("div", {"className": "b", "title": "t"}, "world")
    patches = _roundtrip(old, new)
    assert _kinds(patches) == ["props", "text"]
    assert patches[0].set_props == {"className": "b", "title": "t"}
    assert patches[0].unset_props == ("id",)

    old2 = h("div", None, h("span", None, "x"))
    new2 = h("div", None, h("p", None, "x"))
    assert _kinds(_roundtrip(old2, new2)) == ["replace"]


def test_diff_insert_remove_unkeyed():
    old = h("ul", None, h("li", None, "a"), h("li", None, "b"))
    new = h("ul", None, h("li", None, "a"))
    patches = _roundtrip(old, new)
    assert _kinds(patches) == ["remove"] and patches[0].index == 1
    patches = _roundtrip(new, old)
    assert _kinds(patches) == ["insert"] and patches[0].index == 1


def test_diff_nested_change_path():
    old = h("div", None, h("section", None, h("p", None, "deep")))
    new = h("div", None, h("section", None, h("p", None, "deeper")))
    patches = _roundtrip(old, new)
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
    patches = _roundtrip(old, new)
    assert "move" in _kinds(patches)
    assert "replace" not in _kinds(patches)
    text_patch = [p for p in patches if p.kind == "text"][0]
    assert text_patch.path == (2, 0)


def test_keyed_full_reversal_and_removal():
    items = [h("li", {"key": k}, k) for k in "abcde"]
    _roundtrip(h("ul", None, *items), h("ul", None, *list(reversed(items))))
    smaller = h("ul", None, items[0], items[1], items[3], items[4])
    p2 = _roundtrip(h("ul", None, *items), smaller)
    assert "remove" in _kinds(p2)


def test_apply_patches_does_not_mutate_old():
    old = h("div", {"className": "a"}, "x")
    new = h("div", {"className": "b"}, "y", h("i", None, "z"))
    apply_patches(old, diff(old, new))
    assert old == h("div", {"className": "a"}, "x")


# --------------------------------------------------------------------------
# reactive session state
# --------------------------------------------------------------------------
def test_state_set_emits_dom_diff_frame():
    st = ReactiveSessionState({"count": 0})
    frames: list[str] = []
    st.subscribe(frames.append)
    frame = st.set("count", 1)
    assert frame.startswith("event: dom-diff\n")
    assert frame.endswith("\n\n")
    patch = json_loads(frame)
    assert patch == {"op": "replace", "key": "count", "value": 1}
    assert frames == [frame]


def test_state_add_vs_replace_op():
    st = ReactiveSessionState({})
    add_patch = json_loads(st.set("new_key", "v"))
    assert add_patch["op"] == "add"
    st.set("new_key", "v2")
    rep_patch = json_loads(st.set("new_key", "v3"))
    assert rep_patch["op"] == "replace" and rep_patch["value"] == "v3"


def test_state_subscribers_all_receive():
    st = ReactiveSessionState()
    got: list[str] = []
    st.subscribe(lambda f: got.append(("a", f)))
    st.subscribe(lambda f: got.append(("b", f)))
    st.set("x", 1)
    assert len(got) == 2
    assert got[0][0] == "a" and got[1][0] == "b"
    assert got[0][1] == got[1][1]


def test_state_snapshot_and_get():
    st = ReactiveSessionState({"a": 1})
    st.set("b", 2)
    assert st.snapshot() == {"a": 1, "b": 2}
    assert st.get("a") == 1
    assert st.get("missing", "dflt") == "dflt"


# --------------------------------------------------------------------------
# integration: reactive state drives a Renderer
# --------------------------------------------------------------------------
def test_state_drives_renderer():
    st = ReactiveSessionState({"count": 0})
    r = Renderer()

    def view(state):
        return h("div", {"className": "counter"}, "count: ", str(state["count"]))

    r.render(view(st.snapshot()))
    assert r.html() == '<div class="counter">count: 0</div>'

    # mutate state -> emit frame -> re-render -> patches apply to new tree
    st.set("count", 5)
    patches = r.render(view(st.snapshot()))
    assert _kinds(patches) == ["text"]
    assert r.html() == '<div class="counter">count: 5</div>'

    # a subscriber can drive the renderer reactively
    st2 = ReactiveSessionState({"count": 0})
    r2 = Renderer()
    r2.render(view(st2.snapshot()))
    st2.subscribe(lambda _f: r2.render(view(st2.snapshot())))
    st2.set("count", 9)
    assert r2.html() == '<div class="counter">count: 9</div>'


def json_loads(frame: str) -> dict:
    import json
    return json.loads(frame.split("data: ", 1)[1].strip())


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"WHISP-563 PASS: {passed} passed, {failed} failed")
    print("WHISP563_UI_SUITE_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())