"""WHISP-555 acceptance: ui.form_for auto-generated forms.

Run: python tests/v04/test_whisp_555_auto_form.py
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.fs import Err, Ok  # noqa: E402
from whisper_lang.ui.auto_form import form_for, form_html, parse_submission  # noqa: E402
from whisper_lang.ui.core import render_html  # noqa: E402


@dataclass
class Person:
    name: str
    age: int
    score: float = 0.0
    admin: bool = False
    tags: List[str] = dc_field(default_factory=list)


@dataclass
class Opt:
    nickname: Optional[str] = None
    level: int = 1


def test_form_from_dataclass_structure():
    html = form_html(Person, values={"name": "Ada", "age": 30, "admin": True})
    assert html.startswith("<form")
    assert 'for="form-name"' in html and 'name="age"' in html
    assert 'type="number"' in html and 'step="any"' in html  # score float
    assert 'type="checkbox"' in html and "checked" in html  # admin prefilled True
    assert 'value="Ada"' in html and 'value="30"' in html
    assert "required" in html  # name/age required; admin/score not
    assert ">Name<" in html and ">Age<" in html


def test_parse_submission_typed_values():
    r = parse_submission(Person, {"name": "Ada", "age": "30", "score": "9.5",
                                  "admin": "on", "tags": "a, b ,c"})
    assert isinstance(r, Ok), r
    assert r.value == {"name": "Ada", "age": 30, "score": 9.5,
                       "admin": True, "tags": ["a", "b", "c"]}
    # checkbox absent -> False; optional/default fields fill in
    r2 = parse_submission(Person, {"name": "Bo", "age": "41"})
    assert isinstance(r2, Ok) and r2.value["admin"] is False
    assert r2.value["tags"] == [] or r2.value.get("tags") == []


def test_parse_errors_listed_per_field():
    r = parse_submission(Person, {"age": "thirty", "score": "high"})
    assert isinstance(r, Err), r
    got = {(e.field, e.code) for e in r.error.errors}
    assert ("name", "required") in got, got
    assert ("age", "type") in got and ("score", "type") in got, got


def test_dict_spec_with_enum_and_optional():
    spec = {
        "color": {"type": "str", "choices": ["red", "green", "blue"]},
        "count?": "int",
        "note": {"type": "str", "required": False, "default": "n/a"},
    }
    html = form_html(spec, values={"color": "green"})
    assert "<select" in html and '<option value="green" selected>' in html
    r = parse_submission(spec, {"color": "purple"})
    assert isinstance(r, Err)
    assert ("color", "choice") in {(e.field, e.code) for e in r.error.errors}
    r = parse_submission(spec, {"color": "red", "count?": "3"})
    assert isinstance(r, Ok) and r.value["count?"] == 3 and r.value["note"] == "n/a"


def test_whisper_type_source_text():
    src = (
        "enum Color:\n"
        "    Red\n"
        "    Green\n"
        "    Blue\n"
        "\n"
        "type Person:\n"
        "    name: str\n"
        "    age: int\n"
        "    favorite: Color\n"
        "    nickname: str?\n"
    )
    html = form_html((src, "Person"))
    assert "<select" in html and ">Red<" in html and ">Blue<" in html
    r = parse_submission((src, "Person"),
                         {"name": "Ada", "age": "30", "favorite": "Green"})
    assert isinstance(r, Ok), r
    assert r.value == {"name": "Ada", "age": 30, "favorite": "Green"}
    r2 = parse_submission((src, "Person"),
                          {"name": "Ada", "age": "30", "favorite": "Pink"})
    assert isinstance(r2, Err)


def test_list_of_ints_and_map_json():
    spec = {"scores": "List[int]", "meta": "Map[str, int]"}
    r = parse_submission(spec, {"scores": "1, 2,3", "meta": '{"a": 1}'})
    assert isinstance(r, Ok) and r.value == {"scores": [1, 2, 3], "meta": {"a": 1}}, r
    r = parse_submission(spec, {"scores": "1,x", "meta": "not json"})
    assert isinstance(r, Err)
    got = {e.field for e in r.error.errors}
    assert got == {"scores", "meta"}, got


def test_optional_dataclass_fields():
    html = form_html(Opt)
    # nickname optional -> its input must not carry required
    nick_line = [l for l in html.split("><") if "nickname" in l]
    assert nick_line and "required" not in nick_line[0]
    r = parse_submission(Opt, {})
    assert isinstance(r, Ok) and r.value == {"level": 1}, r


def test_values_are_escaped_in_html():
    html = form_html(Person, values={"name": 'A"B <script>'})
    assert "<script>" not in html
    assert "A&quot;B &lt;script&gt;" in html


def test_form_for_returns_vnode_tree():
    node = form_for(Person)
    assert node.tag == "form" and node.props["method"] == "post"
    assert render_html(node).endswith("</form>")


def test_bad_spec_raises():
    for bad in (42, ("fn main() -> int:\n    return 1\n", "Nope")):
        try:
            form_for(bad)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(f"expected raise for spec {bad!r}")
    r = parse_submission(Person, ["not", "a", "dict"])
    assert isinstance(r, Err)


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-555 PASS: auto-form ({len(tests)} tests) - form_for + typed submission parsing")
    print("WHISP555_AUTO_FORM_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
