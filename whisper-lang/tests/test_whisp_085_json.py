"""WHISP-085 acceptance tests: JSON parser, serializer & typed struct codec.

Acceptance: "pytest tests/test_whisp_085_json.py round-trips typed structs and rejects bad JSON."
Independent reference: Python's ``json`` module.  The parser is checked against a hand-written accept/reject corpus in
the style of JSONTestSuite and, differentially, on thousands of randomly mutated documents (accept/reject decisions and
parsed values must agree wherever the two parsers' documented leniencies do not apply).
"""
import json
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whisper_lang.stdlib import json_lib as j
from whisper_lang.stdlib.json_lib import (Dict, EnumT, Opt, Seq, StructT, T_BOOL, T_FLOAT, T_INT, T_STR, json_decode, json_encode,
                                          json_parse, json_stringify)
from whisper_lang.vm.values import Bool, Enum, Float, Int, List, Map, Option, Result, Str, Struct, wmap


def S(x):
    return Str(x)


def pv(obj):
    """Python JSON data -> Whisper value (the expected parse result)."""
    if obj is None:
        return Option(None)
    if isinstance(obj, bool):
        return Bool(obj)
    if isinstance(obj, int):
        return Int(obj)
    if isinstance(obj, float):
        return Float(obj)
    if isinstance(obj, str):
        return Str(obj)
    if isinstance(obj, list):
        return List(tuple(pv(x) for x in obj))
    return wmap([(Str(k), pv(v)) for k, v in obj.items()])


def info(res):
    assert not res.ok, res
    d = {k.text: v for k, v in res.value.items}
    return d["code"].text, d["line"].n, d["column"].n, d["path"].text, d["message"].text


# ================================================================== parser: accept / reject corpus
ACCEPT = [
    ("[]", List(())), ("{}", Map(())), ("[1]", List((Int(1),))), ("[-0]", List((Int(0),))), ("[0.5]", List((Float(0.5),))),
    ("[1e5]", List((Float(1e5),))), ("[1E+2]", List((Float(100.0),))), ("[1.5e-3]", List((Float(0.0015),))),
    ("[true,false,null]", List((Bool(True), Bool(False), Option(None)))), ('"str"', Str("str")), ("123", Int(123)), ("null", Option(None)),
    (" \t\r\n[ 1 ,\n 2 ]\n", List((Int(1), Int(2)))), ('{"a":{"b":[{}]}}', None), ('["\\u00e9"]', List((Str("é"),))),
    ('["\\ud83d\\ude00"]', List((Str("😀"),))), ('["\\/"]', List((Str("/"),))), ('["\\"\\\\\\/\\b\\f\\n\\r\\t"]', List((Str('"\\/\b\f\n\r\t'),))),
    ('{"":1}', wmap([(S(""), Int(1))])), ("[123456789012345678901234567890]", List((Int(123456789012345678901234567890),))),
    ('["\\u0000"]', List((Str("\x00"),))), ('["é€😀"]', List((Str("é€😀"),))), ("[0e0]", List((Float(0.0),))), ("[-0.0]", None),
    ("﻿[1]", List((Int(1),))), ('{"a":1,"b":2}', wmap([(S("a"), Int(1)), (S("b"), Int(2))])), ("[1.0]", List((Float(1.0),))),
    ('"\\u00e9\\u00E9"', Str("éé")), ("-1", Int(-1)), ("0", Int(0)), ("  true  ", Bool(True)),
]
REJECT = [
    "[1,]", "[,1]", "[1 2]", '{"a":1,}', "{a:1}", "{'a':1}", "['a']", "[01]", "[.5]", "[5.]", "[+1]", "[1e]", "[1.e1]", "[--1]", "[0x10]",
    "[NaN]", "[Infinity]", "[-Infinity]", "[undefined]", "[nul]", "[tru]", "[True]", "[NULL]", '["\\x"]', '["\\u12"]', '["\\u12G4"]',
    '["\\ud800"]', '["\\udc00"]', '["\\ud800\\u0041"]', '["\\ud800\\ud800"]', '["a\nb"]', '["a\tb"]', '["a\x01b"]', '["abc', '"',
    '{"a" 1}', '{"a":}', "{1:2}", '{"a"}', "[[1]", "[1]]", '{"a":1}}', "", "   ", "//c\n[1]", "[1]/*c*/", "[1] x", '{"a":1 "b":2}', "[1,,2]",
    '["a" "b"]', "]", "}", "{", "[", "-", "[1e999]", '{"a":1,"a":2}', "[1.5.2]", "[1-2]", "[1+2]", "{,}", "[:]", '{"a":1:2}', "nulll",
    "truefalse", '[\\u0020"x"]', "[ 1]", "\x0b[1]", '["\\', "[1]\x00",
]


@pytest.mark.parametrize("text,expected", ACCEPT)
def test_valid_documents_parse(text, expected):
    r = json_parse(text)
    assert isinstance(r, Result) and r.ok, r
    if expected is not None:
        assert r.value == expected
    assert r.value == pv(json.loads(text.lstrip("﻿"), parse_constant=None))


@pytest.mark.parametrize("text", REJECT)
def test_invalid_documents_are_rejected_with_a_code_never_an_exception(text):
    r = json_parse(text)
    assert isinstance(r, Result) and not r.ok
    code, line, col, _, msg = info(r)
    assert code.startswith("json_") and msg and line >= 1 and col >= 1


def test_error_positions_and_codes_are_precise():
    assert info(json_parse('{"a": 1,\n  "b": ]}'))[:3] == ("json_syntax", 2, 8)
    assert info(json_parse("[1,\n2,\n  3,]"))[:3] == ("json_syntax", 3, 5)        # points at the offending ']'
    assert info(json_parse('["ok",\n"bad\\q"]'))[:3] == ("json_bad_escape", 2, 5)
    assert info(json_parse("[1] []"))[0] == "json_trailing_data"
    assert info(json_parse('{"a":1,"b":2,"a":3}'))[0] == "json_duplicate_key"
    assert info(json_parse('["unterminated'))[0] == "json_unterminated_string"
    assert info(json_parse("[1e999]"))[0] == "json_bad_number" and info(json_parse("[01]"))[0] == "json_bad_number"
    assert info(json_parse('["\\ud800"]'))[0] == "json_bad_escape"
    assert info(json_parse('["a\x01"]'))[0] == "json_syntax"


def test_options_duplicate_keys_nan_depth_and_types():
    assert json_parse('{"a":1,"a":2}', duplicate_keys="last").value == wmap([(S("a"), Int(2))])
    nan = json_parse("[NaN, Infinity, -Infinity]", allow_nan=True).value.items
    assert math.isnan(nan[0].n) and nan[1].n == math.inf and nan[2].n == -math.inf
    deep = "[" * 100 + "]" * 100
    assert json_parse(deep).ok and info(json_parse(deep, max_depth=50))[0] == "json_depth"
    assert info(json_parse("[" * 5000 + "]" * 5000))[0] == "json_depth"                     # no RecursionError escapes
    assert info(json_parse('{"a":' * 400 + "1" + "}" * 400))[0] == "json_depth"
    for bad in (None, 5, b"[1]", ["x"]):
        assert info(json_parse(bad))[0] == "json_bad_type"
    for kw in ({"max_depth": 0}, {"max_depth": True}, {"duplicate_keys": "first"}):
        assert info(json_parse("[]", **kw))[0] == "json_bad_option"


def test_integers_are_exact_floats_are_floats():
    assert json_parse("12345678901234567890123").value == Int(12345678901234567890123)
    assert json_parse("[1, 1.0, 1e0, -0, -0.0]").value == List((Int(1), Float(1.0), Float(1.0), Int(0), Float(-0.0)))
    assert math.copysign(1, json_parse("-0.0").value.n) == -1
    assert isinstance(json_parse("9007199254740993").value, Int) and json_parse("9007199254740993").value.n == 9007199254740993


def rand_json(rnd, depth=0):
    k = rnd.choice(["int", "float", "str", "bool", "null"] + (["list", "obj"] * 2 if depth < 4 else []))
    if k == "int":
        return rnd.choice([0, 1, -5, 2 ** 53 + 1, -2 ** 70, rnd.randint(-999, 999)])
    if k == "float":
        return rnd.choice([0.5, -1.25, 1e-9, 1e22, 3.141592653589793, 123.456])
    if k == "str":
        return "".join(rnd.choice('ab "\\/\n\t\x01é€😀\x7f{}[],:') for _ in range(rnd.randint(0, 8)))
    if k == "bool":
        return rnd.random() < .5
    if k == "null":
        return None
    if k == "list":
        return [rand_json(rnd, depth + 1) for _ in range(rnd.randint(0, 4))]
    return {rnd.choice(["a", "b", "c", "k e", "é", "", "x1", "y2"]) + str(i): rand_json(rnd, depth + 1) for i in range(rnd.randint(0, 4))}


def _py_strict(text):
    """Python's verdict under OUR documented rules: no NaN/Inf, no dup keys, no inf floats, no lone surrogates."""
    def pairs(ps):
        d = {}
        for k, v in ps:
            if k in d:
                raise ValueError("dup")
            d[k] = v
        return d

    def nof(x):
        f = float(x)
        if math.isinf(f):
            raise ValueError("inf")
        return f

    def bad(_):
        raise ValueError("const")
    v = json.loads(text, object_pairs_hook=pairs, parse_float=nof, parse_constant=bad)

    def surrogate_free(o):
        if isinstance(o, str):
            return not any(0xD800 <= ord(c) <= 0xDFFF for c in o)
        if isinstance(o, list):
            return all(surrogate_free(x) for x in o)
        if isinstance(o, dict):
            return all(surrogate_free(k) and surrogate_free(x) for k, x in o.items())
        return True
    if not surrogate_free(v):
        raise ValueError("surrogate")
    return v


def test_differential_accept_reject_and_values_against_python_json():
    rnd = random.Random(8259)
    mutate_with = list('[]{},:"\\ \n-+.eE0123456789tfnu') + ["true", "null", "\\u", "\\ud83d", "01"]
    accepted = rejected = 0
    for _ in range(3000):
        doc = json.dumps(rand_json(rnd), ensure_ascii=rnd.random() < .5, indent=rnd.choice([None, 1, 2]))
        for variant in (doc, doc):
            text = variant
            if rnd.random() < .85:
                for _m in range(rnd.randint(1, 2)):
                    pos = rnd.randrange(len(text) + 1)
                    op = rnd.choice(["ins", "del", "rep"])
                    ch = rnd.choice(mutate_with)
                    text = text[:pos] + ch + text[pos:] if op == "ins" else (text[:pos] + text[pos + 1:] if op == "del" else text[:pos] + ch + text[pos + 1:])
            try:
                want = _py_strict(text)
                py_ok = True
            except (ValueError, RecursionError):
                py_ok = False
            mine = json_parse(text)
            if py_ok:
                assert mine.ok, (text, mine)
                assert mine.value == pv(want), text
                accepted += 1
            else:
                assert not mine.ok, text
                rejected += 1
    assert accepted > 500 and rejected > 500          # the corpus really exercised both outcomes


# ================================================================== serializer
def test_stringify_matches_python_json_compact_pretty_and_ascii():
    rnd = random.Random(1)
    for _ in range(400):
        obj = rand_json(rnd)
        v = pv(obj)
        sk = json.loads(json.dumps(obj, sort_keys=True))
        ours = json_stringify(v)
        assert ours.ok and json.loads(ours.value.text) == obj
        assert ours.value.text == json.dumps(obj, separators=(",", ":"), ensure_ascii=False, sort_keys=True), obj
        assert json_stringify(v, indent=2).value.text == json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True), obj
        ascii_text = json_stringify(v, ensure_ascii=True).value.text
        assert ascii_text.isascii() and ascii_text == json.dumps(obj, separators=(",", ":"), ensure_ascii=True, sort_keys=True), obj
        assert json_parse(ours.value.text).value == v == json_parse(ascii_text).value
        assert sk == json.loads(ascii_text)


def test_parse_of_stringify_round_trips_every_value():
    rnd = random.Random(2)
    for _ in range(500):
        v = pv(rand_json(rnd))
        assert json_parse(json_stringify(v).value.text).value == v
        assert json_parse(json_stringify(v, indent=4).value.text).value == v


def test_stringify_rejects_what_json_cannot_hold_and_validates_options():
    for bad, code in [(Float(math.nan), "json_non_finite"), (Float(math.inf), "json_non_finite"),
                      (wmap([(Int(1), Int(2))]), "json_bad_key"), (S("\ud800"), "json_bad_value"),
                      (Result(True, Int(1)), "json_bad_value"), (object(), "json_bad_value")]:
        r = json_stringify(bad)
        assert info(r)[0] == code, (bad, r)
    assert json_stringify(Float(math.nan), allow_nan=True).value == S("NaN")
    assert info(json_stringify(List((Int(1), List((Float(math.inf),))))))[3] == "$[1][0]"
    for ind in (-1, 99, True, 1.5, "2"):
        assert info(json_stringify(Int(1), indent=ind))[0] == "json_bad_option"
    assert json_stringify(Int(1), indent=0).value == S("1")
    assert json_stringify(Float(-0.0)).value == S("-0.0") and json_stringify(Float(1e22)).value == S("1e+22")


# ================================================================== typed struct codec
ADDRESS = StructT("Address", [("street", T_STR), ("zip", T_STR), ("floor", Opt(T_INT))])
SHAPE = EnumT("Shape", [("Unit", ()), ("Circle", (T_FLOAT,)), ("Rect", (T_FLOAT, T_FLOAT)), ("Tagged", (T_STR,))])
USER = StructT("User", [("id", T_INT), ("name", T_STR), ("active", T_BOOL), ("score", T_FLOAT), ("nick", Opt(T_STR)),
                        ("tags", Seq(T_STR)), ("addr", ADDRESS), ("prev", Opt(ADDRESS)), ("attrs", Dict(T_INT)),
                        ("shapes", Seq(SHAPE)), ("matrix", Seq(Seq(T_FLOAT)))])


def addr(street="1 Main", zip_="02134", floor=None):
    return Struct("Address", (("street", S(street)), ("zip", S(zip_)), ("floor", Option(None if floor is None else Int(floor)))))


def user(**over):
    base = dict(id=Int(7), name=S("Ada"), active=Bool(True), score=Float(9.5), nick=Option(S("ada")),
                tags=List((S("a"), S("b"))), addr=addr(floor=3), prev=Option(addr("2 Side", "10001")),
                attrs=wmap([(S("age"), Int(36)), (S("level"), Int(2))]),
                shapes=List((Enum("Shape", "Unit"), Enum("Shape", "Circle", (Float(1.5),)), Enum("Shape", "Rect", (Float(2.0), Float(3.0))),
                             Enum("Shape", "Tagged", (S("x"),)))),
                matrix=List((List((Float(1.0), Float(2.0))), List(()))))
    base.update(over)
    return Struct("User", tuple((n, base[n]) for n, _ in USER.fields))


def test_typed_struct_round_trip_with_nested_option_list_map_enum():
    u = user()
    enc = json_encode(u, USER)
    assert enc.ok
    dec = json_decode(enc.value.text, USER)
    assert dec.ok and dec.value == u
    assert json_decode(json_encode(u, USER, indent=2).value.text, USER).value == u
    assert json_decode(json_encode(u, USER, ensure_ascii=True).value.text, USER).value == u


def test_encoding_uses_declared_field_order_and_serde_style_enums():
    text = json_encode(user(), USER).value.text
    obj = json.loads(text)
    assert list(obj) == [n for n, _ in USER.fields]
    assert list(obj["addr"]) == ["street", "zip", "floor"] and obj["addr"]["floor"] == 3 and obj["nick"] == "ada"
    assert obj["shapes"] == ["Unit", {"Circle": 1.5}, {"Rect": [2.0, 3.0]}, {"Tagged": "x"}]
    assert json.loads(json_encode(user(nick=Option(None), prev=Option(None)), USER).value.text)["nick"] is None


def test_decode_fills_missing_options_but_not_required_fields():
    d = json_decode('{"street":"s","zip":"z"}', ADDRESS).value
    assert dict(d.fields)["floor"] == Option(None)
    r = json_decode('{"street":"s"}', ADDRESS)
    assert info(r)[0] == "json_missing_field" and "'zip'" in info(r)[4]


def test_decode_errors_report_the_json_path():
    base = json.loads(json_encode(user(), USER).value.text)
    cases = [
        (lambda o: o["addr"].update(zip=5), "json_type_mismatch", "$.addr.zip"),
        (lambda o: o["tags"].__setitem__(1, 9), "json_type_mismatch", "$.tags[1]"),
        (lambda o: o["attrs"].update(age="x"), "json_type_mismatch", "$.attrs.age"),
        (lambda o: o["prev"].pop("street"), "json_missing_field", "$.prev"),
        (lambda o: o["shapes"].__setitem__(2, {"Rect": [1.0]}), "json_type_mismatch", "$.shapes[2].Rect"),
        (lambda o: o["shapes"].__setitem__(0, "Hexagon"), "json_unknown_variant", "$.shapes[0]"),
        (lambda o: o["shapes"].__setitem__(1, "Circle"), "json_type_mismatch", "$.shapes[1]"),
        (lambda o: o["matrix"][0].append("nope"), "json_type_mismatch", "$.matrix[0][2]"),
        (lambda o: o.update(extra=1), "json_unknown_field", "$.extra"),
        (lambda o: o.update(id=1.0), "json_type_mismatch", "$.id"),
        (lambda o: o.update(id=True), "json_type_mismatch", "$.id"),
        (lambda o: o.update(name=None), "json_type_mismatch", "$.name"),
        (lambda o: o.update(active=1), "json_type_mismatch", "$.active"),
    ]
    for mutate, want_code, want_path in cases:
        o = json.loads(json.dumps(base))
        mutate(o)
        r = json_decode(json.dumps(o), USER)
        code, _, _, path, msg = info(r)
        assert (code, path) == (want_code, want_path), (want_path, code, path, msg)


def test_numeric_strictness_int_is_exact_float_accepts_integers():
    assert json_decode("5", T_INT).value == Int(5) and info(json_decode("5.0", T_INT))[0] == "json_type_mismatch"
    assert json_decode("5", T_FLOAT).value == Float(5.0) and json_decode("5.25", T_FLOAT).value == Float(5.25)
    assert json_decode("123456789012345678901234567890", T_INT).value.n == 123456789012345678901234567890
    assert json_decode("null", Opt(T_INT)).value == Option(None) and json_decode("3", Opt(T_INT)).value == Option(Int(3))
    assert info(json_decode("null", T_INT))[0] == "json_type_mismatch"


def test_unknown_fields_can_be_ignored_and_syntax_errors_pass_through():
    r = json_decode('{"street":"s","zip":"z","floor":2,"junk":[1,2]}', ADDRESS, unknown_fields="ignore")
    assert r.ok and dict(r.value.fields)["floor"] == Option(Int(2))
    assert info(json_decode('{"street":"s","zip":"z","junk":1}', ADDRESS))[0] == "json_unknown_field"
    assert info(json_decode('{"street": }', ADDRESS))[0] == "json_syntax"
    assert info(json_decode("{}", ADDRESS, unknown_fields="maybe"))[0] == "json_bad_option"


def test_encode_validates_the_value_against_the_schema():
    bad_cases = [
        (Struct("User", (("id", Int(1)),)), USER, "json_missing_field"),
        (Struct("Other", ()), ADDRESS, "json_type_mismatch"),
        (addr().__class__("Address", addr().fields + (("extra", Int(1)),)), ADDRESS, "json_unknown_field"),
        (Int(1), T_STR, "json_type_mismatch"), (Bool(True), T_INT, "json_type_mismatch"), (Int(1), Opt(T_INT), "json_type_mismatch"),
        (Enum("Shape", "Nope"), SHAPE, "json_unknown_variant"), (Enum("Shape", "Circle", ()), SHAPE, "json_type_mismatch"),
        (Enum("Other", "Unit"), SHAPE, "json_type_mismatch"), (List((Int(1), S("x"))), Seq(T_INT), "json_type_mismatch"),
        (wmap([(S("a"), S("x"))]), Dict(T_INT), "json_type_mismatch"),
    ]
    for value, schema, want in bad_cases:
        assert info(json_encode(value, schema))[0] == want, (value, want)
    r = json_encode(user(addr=addr(zip_="ok")), USER)
    assert r.ok
    bad_nested = user(tags=List((S("a"), Int(2))))
    assert info(json_encode(bad_nested, USER))[3] == "$.tags[1]"
    assert json_encode(Int(3), T_FLOAT).value == S("3.0")           # an Int may fill a Float slot


def rand_typed(rnd):
    return user(id=Int(rnd.randint(-10 ** 12, 10 ** 12)), name=S("".join(rnd.choice('aé"\\\n 😀') for _ in range(rnd.randint(0, 6)))),
                active=Bool(rnd.random() < .5), score=Float(rnd.choice([0.1, -3.5, 1e100])),
                nick=Option(None) if rnd.random() < .5 else Option(S(str(rnd.random()))),
                tags=List(tuple(S(f"t{i}") for i in range(rnd.randint(0, 4)))),
                addr=addr(zip_=str(rnd.randint(0, 99999)), floor=rnd.choice([None, 0, 12])),
                prev=Option(None) if rnd.random() < .5 else Option(addr("p")),
                attrs=wmap([(S(f"k{i}"), Int(i * 7)) for i in range(rnd.randint(0, 3))]),
                shapes=List(tuple(rnd.choice([Enum("Shape", "Unit"), Enum("Shape", "Circle", (Float(rnd.random()),))]) for _ in range(rnd.randint(0, 3)))),
                matrix=List(tuple(List(tuple(Float(rnd.random()) for _ in range(rnd.randint(0, 3)))) for _ in range(rnd.randint(0, 3)))))


def test_typed_round_trip_property():
    rnd = random.Random(85)
    for i in range(300):
        u = rand_typed(rnd)
        text = json_encode(u, USER, indent=rnd.choice([None, 2])).value.text
        back = json_decode(text, USER)
        assert back.ok and back.value == u, (i, text)
        assert json_encode(back.value, USER).value == json_encode(u, USER).value


def test_schema_definitions_reject_duplicates():
    with pytest.raises(ValueError):
        StructT("Bad", [("a", T_INT), ("a", T_STR)])
    with pytest.raises(ValueError):
        EnumT("Bad", [("A", ()), ("A", ())])
    assert info(json_decode("1", object()))[0] == "json_bad_schema"
    assert info(json_encode(Int(1), "Int"))[0] == "json_bad_schema"


def test_file_helpers(tmp_path):
    u = user()
    p = tmp_path / "u.json"
    assert j.json_write_file(p, json_parse(json_encode(u, USER).value.text).value, indent=2).ok
    assert json_decode(p.read_text(encoding="utf-8"), USER).value == u
    assert j.json_read_file(p).value == json_parse(p.read_text(encoding="utf-8")).value
    assert info(j.json_read_file(tmp_path / "none.json"))[0] == "io_not_found"
    (tmp_path / "bin.json").write_bytes(b"[\xff]")
    assert info(j.json_read_file(tmp_path / "bin.json"))[0] == "io_not_utf8"
    (tmp_path / "bad.json").write_text("[1,]", encoding="utf-8")
    assert info(j.json_read_file(tmp_path / "bad.json"))[0] == "json_syntax"
    assert info(j.json_write_file(tmp_path / "no" / "dir.json", Int(1)))[0] == "io_error"
    assert info(j.json_write_file(p, Float(math.nan)))[0] == "json_non_finite"


def test_large_document_parses_in_reasonable_time():
    import time
    big = json.dumps([{"id": i, "name": f"item-{i}", "tags": ["a", "b", "c"], "v": i * 0.5} for i in range(20000)])
    t0 = time.perf_counter()
    r = json_parse(big)
    assert r.ok and len(r.value.items) == 20000 and time.perf_counter() - t0 < 15


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("WHISP-085 PASS: strict JSON parse/serialize and typed struct codec round-trip; bad JSON rejected")
    raise SystemExit(rc)
