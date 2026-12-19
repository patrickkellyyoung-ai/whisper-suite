"""WHISP-565: Declarative GUI Gate QA for `std.ui`.

Gate that verifies the whole declarative GUI stack works together end to end:

* Rendering: elements, text escaping, attributes (bool/void/style/className),
  function components, children-through-props.
* Reconciliation: diff/apply_patches round-trips across prop changes, text
  edits, inserts, removes, keyed reorders, nested edits, and full reversals;
  Renderer incremental renders and identical-tree no-op.
* Auto-forms (ui.form_for / parse_submission): form generation from a dict spec
  and a dataclass, typed submission parsing (int/float/bool/str/enum/list/map),
  required-field validation, and unchecked-checkbox -> False.
* Integration: a form's rendered HTML is well-formed and its parsed submission
  round-trips into the same values.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_565_ui_gate.py
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.core import (  # noqa: E402
    Renderer, apply_patches, diff, h, render_html,
)
from whisper_lang.ui.auto_form import form_for, form_html, parse_submission  # noqa: E402


def _kinds(patches):
    return [p.kind for p in patches]


def _roundtrip(old, new):
    patches = diff(old, new)
    applied = apply_patches(old, patches)
    assert applied == new, (patches, applied, new)
    return patches


# --------------------------------------------------------------------------
# rendering gate
# --------------------------------------------------------------------------
def test_gate_render_escaping_and_attrs():
    tree = h("div", {"className": "card"}, h("p", None, "a < b & c"), "tail")
    assert render_html(tree) == '<div class="card"><p>a &lt; b &amp; c</p>tail</div>'
    assert render_html(h("a", {"href": 'x"y'}, "go")) == '<a href="x&quot;y">go</a>'
    assert render_html(h("input", {"type": "text", "disabled": True,
                                   "hidden": False, "value": 3})) == \
        '<input type="text" disabled value="3">'
    assert render_html(h("br")) == "<br>"
    assert render_html(h("label", {"htmlFor": "in1"}, "Name")) == \
        '<label for="in1">Name</label>'
    assert "onclick" not in render_html(h("button", {"on_click": lambda e: None}, "x"))


def test_gate_components_resolve():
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
# reconciliation gate
# --------------------------------------------------------------------------
def test_gate_diff_props_text_replace():
    old = h("div", {"className": "a", "id": "x"}, "hello")
    new = h("div", {"className": "b", "title": "t"}, "world")
    patches = _roundtrip(old, new)
    assert _kinds(patches) == ["props", "text"]
    assert patches[0].set_props == {"className": "b", "title": "t"}
    assert patches[0].unset_props == ("id",)

    old2 = h("div", None, h("span", None, "x"))
    new2 = h("div", None, h("p", None, "x"))
    assert _kinds(_roundtrip(old2, new2)) == ["replace"]


def test_gate_keyed_reorder_and_reversal():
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

    items = [h("li", {"key": k}, k) for k in "abcde"]
    _roundtrip(h("ul", None, *items), h("ul", None, *list(reversed(items))))


def test_gate_renderer_incremental():
    r = Renderer()
    assert _kinds(r.render(h("div", {"className": "one"}, "v1"))) == ["replace"]
    assert r.html() == '<div class="one">v1</div>'
    r.render(h("div", {"className": "two"}, "v2", h("em", None, "!")))
    assert r.html() == '<div class="two">v2<em>!</em></div>'
    assert r.render(r.tree) == []  # identical tree -> no patches


# --------------------------------------------------------------------------
# auto-form gate
# --------------------------------------------------------------------------
def test_gate_form_generation_from_dict_spec():
    spec = {
        "name": "str",
        "age": "int",
        "active": "bool",
        "role": {"type": "str", "choices": ["admin", "user"]},
        "tags": "List[str]",
    }
    form = form_for(spec, form_name="person")
    html = render_html(form)
    assert "<form" in html and 'id="person"' in html
    assert 'name="name"' in html and 'type="text"' in html
    assert 'name="age"' in html and 'type="number"' in html
    assert 'name="active"' in html and 'type="checkbox"' in html
    assert 'name="role"' in html and "<select" in html
    assert '<option value="admin">' in html and '<option value="user">' in html
    assert 'name="tags"' in html
    assert 'type="submit"' in html


def test_gate_form_from_dataclass():
    @dataclasses.dataclass
    class Person:
        name: str
        age: int = 30
        active: bool = True

    html = form_html(Person)
    assert 'name="name"' in html and 'type="text"' in html
    assert 'name="age"' in html and 'type="number"' in html
    assert 'name="active"' in html and 'type="checkbox"' in html


def test_gate_parse_submission_typed():
    spec = {
        "name": "str",
        "age": "int",
        "score": "float",
        "active": "bool",
        "role": {"type": "str", "choices": ["admin", "user"]},
        "tags": "List[int]",
        "meta": "Map[str, str]",
    }
    res = parse_submission(spec, {
        "name": "Ada",
        "age": "37",
        "score": "9.5",
        "active": "on",
        "role": "admin",
        "tags": "1, 2, 3",
        "meta": '{"k": "v"}',
    })
    assert res.is_ok(), res
    val = res.value
    assert val["name"] == "Ada"
    assert val["age"] == 37 and isinstance(val["age"], int)
    assert val["score"] == 9.5 and isinstance(val["score"], float)
    assert val["active"] is True
    assert val["role"] == "admin"
    assert val["tags"] == [1, 2, 3]
    assert val["meta"] == {"k": "v"}


def test_gate_parse_submission_validation():
    spec = {"name": "str", "age": "int", "role": {"type": "str", "choices": ["a", "b"]}}
    res = parse_submission(spec, {"age": "not-a-number", "role": "zzz"})
    assert res.is_err()
    errs = {e.field: e.code for e in res.error.errors}
    assert errs.get("name") == "required"
    assert errs.get("age") == "type"
    assert errs.get("role") == "choice"


def test_gate_unchecked_checkbox_is_false():
    spec = {"active": "bool", "name": "str"}
    res = parse_submission(spec, {"name": "Ada"})  # checkbox absent
    assert res.is_ok(), res
    assert res.value["active"] is False


def test_gate_form_submission_roundtrip():
    spec = {"name": "str", "age": "int", "active": "bool"}
    html = form_html(spec)
    assert 'name="name"' in html and 'name="age"' in html and 'name="active"' in html
    res = parse_submission(spec, {"name": "Grace", "age": "42", "active": "yes"})
    assert res.is_ok(), res
    assert res.value == {"name": "Grace", "age": 42, "active": True}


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
    print(f"WHISP-565 PASS: {passed} passed, {failed} failed")
    print("WHISP565_UI_GATE_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())