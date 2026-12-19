"""Tests for the JSON Schema -> GBNF compiler (ATLAS3-092).

To check that the grammar accepts the right documents, the tests include a
small GBNF matcher covering the subset this compiler emits: quoted literals,
character classes (negation, ranges, escapes), rule references, groups,
alternation and the ? * + operators. Matching is set-based over end positions,
and repetition runs to a fixpoint, so empty matches cannot loop.
"""

import json
import os
import random
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json_schema_gbnf as jg  # noqa: E402


# ---- minimal GBNF parser and matcher -------------------------------------------

def _unescape(ch):
    return {"n": "\n", "t": "\t", "r": "\r"}.get(ch, ch)


class Grammar:
    def __init__(self, text: str):
        self.rules = {}
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            name, _, body = line.partition(" ::= ")
            self.rules[name] = self._parse(body)

    # tokenizer -----------------------------------------------------------------
    def _parse(self, body):
        self.toks = []
        i = 0
        while i < len(body):
            c = body[i]
            if c == " ":
                i += 1
            elif c == '"':
                j = i + 1
                buf = []
                while body[j] != '"':
                    if body[j] == "\\":
                        buf.append(_unescape(body[j + 1]))
                        j += 2
                    else:
                        buf.append(body[j])
                        j += 1
                self.toks.append(("lit", "".join(buf)))
                i = j + 1
            elif c == "[":
                j = i + 1
                neg = False
                if body[j] == "^":
                    neg = True
                    j += 1
                items = []
                while body[j] != "]":
                    if body[j] == "\\":
                        ch = _unescape(body[j + 1])
                        j += 2
                    else:
                        ch = body[j]
                        j += 1
                    if j + 1 < len(body) and body[j] == "-" and body[j + 1] != "]":
                        hi = body[j + 1]
                        j += 2
                        items.append((ch, hi))
                    else:
                        items.append((ch, ch))
                self.toks.append(("cls", neg, items))
                i = j + 1
            elif c in "()|?*+":
                self.toks.append((c,))
                i += 1
            else:
                j = i
                while j < len(body) and (body[j].isalnum() or body[j] in "-_"):
                    j += 1
                if j == i:
                    raise ValueError(f"bad grammar char {c!r} in {body!r}")
                self.toks.append(("ref", body[i:j]))
                i = j
        self.pos = 0
        node = self._alt()
        if self.pos != len(self.toks):
            raise ValueError(f"trailing tokens in {body!r}")
        return node

    def _peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def _alt(self):
        opts = [self._seq()]
        while self._peek() == ("|",):
            self.pos += 1
            opts.append(self._seq())
        return opts[0] if len(opts) == 1 else ("alt", opts)

    def _seq(self):
        items = []
        while self._peek() is not None and self._peek() not in (("|",), (")",)):
            items.append(self._postfix())
        return ("seq", items)

    def _postfix(self):
        atom = self._atom()
        nxt = self._peek()
        if nxt in (("?",), ("*",), ("+",)):
            self.pos += 1
            return {"?": ("rep", atom, 0, 1), "*": ("rep", atom, 0, None),
                    "+": ("rep", atom, 1, None)}[nxt[0]]
        return atom

    def _atom(self):
        tok = self.toks[self.pos]
        self.pos += 1
        if tok[0] == "lit":
            return ("lit", tok[1])
        if tok[0] == "cls":
            return ("cls", tok[1], tok[2])
        if tok[0] == "ref":
            return ("ref", tok[1])
        if tok == ("(",):
            node = self._alt()
            if self._peek() != (")",):
                raise ValueError("missing )")
            self.pos += 1
            return node
        raise ValueError(f"unexpected token {tok}")

    # matcher --------------------------------------------------------------------
    def accepts(self, text: str, start_rule: str = "root") -> bool:
        self.text = text
        self.memo = {}
        return len(text) in self.match(("ref", start_rule), 0)

    def match(self, node, p):
        kind = node[0]
        s = self.text
        if kind == "lit":
            return {p + len(node[1])} if s.startswith(node[1], p) else set()
        if kind == "cls":
            if p >= len(s):
                return set()
            c = s[p]
            hit = any(lo <= c <= hi for lo, hi in node[2])
            return {p + 1} if hit != node[1] else set()
        if kind == "ref":
            key = (node[1], p)
            if key not in self.memo:
                self.memo[key] = set()
                self.memo[key] = self.match(self.rules[node[1]], p)
            return self.memo[key]
        if kind == "seq":
            cur = {p}
            for item in node[1]:
                nxt = set()
                for q in cur:
                    nxt |= self.match(item, q)
                cur = nxt
                if not cur:
                    return set()
            return cur
        if kind == "alt":
            out = set()
            for opt in node[1]:
                out |= self.match(opt, p)
            return out
        if kind == "rep":
            # Only lo in {0, 1} occurs in the emitted grammars. For an unbounded
            # repeat, positions already expanded are not re-expanded, so empty
            # matches cannot loop.
            _, inner, lo, hi = node
            results = {p} if lo == 0 else set()
            frontier = {p}
            expanded = set()
            count = 0
            while frontier and (hi is None or count < hi):
                count += 1
                nxt = set()
                for q in frontier:
                    nxt |= self.match(inner, q)
                if count >= lo:
                    results |= nxt
                if hi is None:
                    expanded |= frontier
                    frontier = nxt - expanded
                else:
                    frontier = nxt
            return results
        raise ValueError(kind)


def accepts(grammar_text, doc):
    return Grammar(grammar_text).accepts(doc)


# ---- schemas -------------------------------------------------------------------

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "active": {"type": "boolean"},
    },
    "required": ["name", "age", "active"],
}


# ---- grammar output ------------------------------------------------------------------

def test_output_starts_with_root_rule():
    g = jg.compile_schema(PERSON)
    assert g.splitlines()[0].startswith("root ::= ")


def test_compilation_is_deterministic():
    assert jg.compile_schema(PERSON) == jg.compile_schema(PERSON)


def test_primitives_are_defined():
    g = jg.compile_schema(PERSON)
    for name in ("ws ::=", "string ::=", "integer ::=", "number ::=", "boolean ::=", "null ::="):
        assert name in g


# ---- accept / reject -----------------------------------------------------------------

def test_accepts_valid_object():
    g = jg.compile_schema(PERSON)
    assert accepts(g, '{"name": "Ada", "age": 36, "active": true}')


def test_accepts_compact_and_spaced_forms():
    g = jg.compile_schema(PERSON)
    assert accepts(g, '{"name":"Ada","age":36,"active":false}')
    assert accepts(g, '  {\n "name" : "Ada" ,\n "age" : 36 , "active" : true }  ')


def test_rejects_missing_required_property():
    g = jg.compile_schema(PERSON)
    assert not accepts(g, '{"name": "Ada", "age": 36}')


def test_rejects_wrong_type():
    g = jg.compile_schema(PERSON)
    assert not accepts(g, '{"name": 7, "age": 36, "active": true}')
    assert not accepts(g, '{"name": "Ada", "age": 3.5, "active": true}')


def test_rejects_wrong_property_order_for_required_keys():
    g = jg.compile_schema(PERSON)
    assert not accepts(g, '{"age": 36, "name": "Ada", "active": true}')


def test_rejects_trailing_comma():
    g = jg.compile_schema(PERSON)
    assert not accepts(g, '{"name": "Ada", "age": 36, "active": true,}')


def test_rejects_non_json_text():
    g = jg.compile_schema(PERSON)
    assert not accepts(g, "hello")


def test_string_escapes_are_accepted():
    g = jg.compile_schema({"type": "string"})
    assert accepts(g, '"a\\"b\\\\c\\n"')
    assert not accepts(g, '"unterminated')


def test_integer_rules():
    g = jg.compile_schema({"type": "integer"})
    assert accepts(g, "-42") and accepts(g, "0")
    assert not accepts(g, "01") and not accepts(g, "1.0")


def test_number_rules():
    g = jg.compile_schema({"type": "number"})
    assert accepts(g, "-1.5e3") and accepts(g, "7")
    assert not accepts(g, "1.") and not accepts(g, "01")


def test_boolean_and_null():
    assert accepts(jg.compile_schema({"type": "boolean"}), "true")
    assert not accepts(jg.compile_schema({"type": "boolean"}), "yes")
    assert accepts(jg.compile_schema({"type": "null"}), "null")


def test_optional_property_may_be_omitted():
    schema = {"type": "object",
              "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
              "required": []}
    g = jg.compile_schema(schema)
    assert accepts(g, "{}")
    assert accepts(g, '{"a": 1}')
    assert accepts(g, '{"b": 2}')
    assert accepts(g, '{"a": 1, "b": 2}')


def test_optional_middle_property_comma_placement():
    schema = {"type": "object",
              "properties": {"a": {"type": "integer"}, "b": {"type": "integer"},
                             "c": {"type": "integer"}},
              "required": ["a", "c"]}
    g = jg.compile_schema(schema)
    assert accepts(g, '{"a": 1, "c": 3}')
    assert accepts(g, '{"a": 1, "b": 2, "c": 3}')
    assert not accepts(g, '{"a": 1, , "c": 3}')
    assert not accepts(g, '{"a": 1, "c": 3,}')


def test_enum_accepts_only_listed_values():
    g = jg.compile_schema({"enum": ["red", "green"]})
    assert accepts(g, '"red"') and accepts(g, '"green"')
    assert not accepts(g, '"blue"')


def test_const_accepts_only_that_value():
    g = jg.compile_schema({"const": 5})
    assert accepts(g, "5") and not accepts(g, "6")


def test_array_of_strings():
    g = jg.compile_schema({"type": "array", "items": {"type": "string"}})
    assert accepts(g, "[]")
    assert accepts(g, '["a", "b", "c"]')
    assert not accepts(g, '["a",]')


def test_array_min_items_one_rejects_empty():
    g = jg.compile_schema({"type": "array", "items": {"type": "integer"}, "minItems": 1})
    assert not accepts(g, "[]")
    assert accepts(g, "[1]")


def test_nested_object_in_array():
    schema = {"type": "array", "items": PERSON}
    g = jg.compile_schema(schema)
    doc = '[{"name": "A", "age": 1, "active": false}, {"name": "B", "age": 2, "active": true}]'
    assert accepts(g, doc)
    assert not accepts(g, '[{"name": "A"}]')


def test_anyof_accepts_either_branch():
    g = jg.compile_schema({"anyOf": [{"type": "integer"}, {"type": "string"}]})
    assert accepts(g, "3") and accepts(g, '"x"')
    assert not accepts(g, "true")


def test_oneof_is_alternation_too():
    g = jg.compile_schema({"oneOf": [{"type": "boolean"}, {"type": "null"}]})
    assert accepts(g, "null") and accepts(g, "false")


def test_empty_object_schema_accepts_empty_object():
    g = jg.compile_schema({"type": "object", "properties": {}})
    assert accepts(g, "{}")
    assert not accepts(g, '{"x": 1}')


def test_property_key_with_quote_is_escaped():
    schema = {"type": "object", "properties": {'say"hi': {"type": "boolean"}},
              "required": ['say"hi']}
    g = jg.compile_schema(schema)
    assert accepts(g, '{"say\\"hi": true}')


def test_annotations_are_ignored():
    schema = dict(PERSON, title="Person", description="a person", **{"$schema": "x"})
    g = jg.compile_schema(schema)
    assert accepts(g, '{"name": "A", "age": 1, "active": true}')


# ---- rejections at compile time --------------------------------------------------------

@pytest.mark.parametrize("schema", [
    {"type": "string", "pattern": "^a"},
    {"type": "string", "minLength": 3},
    {"$ref": "#/defs/x"},
    {"type": "array", "items": {"type": "integer"}, "maxItems": 3},
    {"type": "array", "items": {"type": "integer"}, "minItems": 2},
    {"type": "magic"},
    {},
    {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["zz"]},
    {"enum": []},
    {"enum": [{"x": 1}]},
    {"type": "array"},
])
def test_unsupported_schema_is_refused(schema):
    with pytest.raises(jg.SchemaError):
        jg.compile_schema(schema)


def test_non_object_schema_refused():
    with pytest.raises(jg.SchemaError):
        jg.compile_schema(["not", "a", "schema"])


# ---- cross-check against Python's json module -------------------------------------------

def _random_person(rng):
    doc = {"name": "".join(rng.choice("abc \"\\") for _ in range(rng.randint(0, 6))),
           "age": rng.randint(-50, 200),
           "active": rng.random() < 0.5}
    return doc


def test_grammar_agrees_with_json_on_generated_documents():
    g = jg.compile_schema(PERSON)
    rng = random.Random(85)
    for _ in range(60):
        doc = _random_person(rng)
        assert accepts(g, json.dumps(doc)), doc


def test_grammar_rejects_mutated_documents():
    g = jg.compile_schema(PERSON)
    rng = random.Random(86)
    for _ in range(40):
        doc = _random_person(rng)
        text = json.dumps(doc)
        cut = rng.randint(1, len(text) - 1)
        # A strict prefix of a complete object is never itself a complete object.
        assert not accepts(g, text[:cut]), text[:cut]


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-092-R2 PASS")
    raise SystemExit(code)
