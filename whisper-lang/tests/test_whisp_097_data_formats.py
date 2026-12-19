"""WHISP-097 acceptance tests: CSV & TOML parser/writer returning Result.

Acceptance: "pytest tests/test_whisp_097_data_formats.py round-trips valid CSV & TOML files."
Independent references: Python's ``csv`` module (both directions, on randomized adversarial cells) and ``tomllib`` (the
emitter's output must be accepted by a real TOML 1.0 parser and decode to the same data).
"""
import csv
import io
import math
import random
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whisper_lang.stdlib import data_formats as df
from whisper_lang.stdlib.data_formats import (csv_emit, csv_parse, from_value, toml_datetime, toml_emit, toml_parse, to_value)
from whisper_lang.vm.values import Bool, Float, Int, List, Map, Result, Str, Struct, wmap


def S(x):
    return Str(x)


def rows_of(res):
    assert res.ok, from_value(res.value)
    return from_value(res.value)


def code(res):
    assert not res.ok
    return dict(res.value.items)[S("code")].text, dict(res.value.items)[S("line")].n, dict(res.value.items)[S("column")].n


# ================================================================== CSV: parsing
def test_basic_csv_with_header_becomes_list_of_maps_of_str():
    r = csv_parse("name,qty,price\nbolt,10,0.25\nnut,5,0.1\n")
    assert isinstance(r, Result) and r.ok and isinstance(r.value, List)
    assert rows_of(r) == [{"name": "bolt", "qty": "10", "price": "0.25"}, {"name": "nut", "qty": "5", "price": "0.1"}]
    assert all(isinstance(row, Map) for row in r.value.items)


def test_rfc4180_quoting_rules():
    text = 'a,b,c\r\n"hello, world","she said ""hi""","line1\r\nline2"\r\n'
    assert rows_of(csv_parse(text)) == [{"a": "hello, world", "b": 'she said "hi"', "c": "line1\r\nline2"}]


@pytest.mark.parametrize("nl", ["\n", "\r\n", "\r"])
def test_all_line_endings_and_missing_final_newline(nl):
    text = nl.join(["x,y", "1,2", "3,4"])
    assert rows_of(csv_parse(text)) == [{"x": "1", "y": "2"}, {"x": "3", "y": "4"}]
    assert rows_of(csv_parse(text + nl)) == [{"x": "1", "y": "2"}, {"x": "3", "y": "4"}]


def test_bom_blank_lines_empty_fields_and_unicode():
    r = rows_of(csv_parse("\ufeffa,b,c\n\n1,,3\n\n\n,é€,\"\"\n"))
    assert r == [{"a": "1", "b": "", "c": "3"}, {"a": "", "b": "é€", "c": ""}]
    assert rows_of(csv_parse("")) == [] and rows_of(csv_parse("a,b\n")) == [] and rows_of(csv_parse("\n\n")) == []


def test_header_false_gives_lists_and_other_delimiters_work():
    assert rows_of(csv_parse("1;2\n3;4\n", delimiter=";", header=False)) == [["1", "2"], ["3", "4"]]
    assert rows_of(csv_parse("a\tb\n1\t2\n", delimiter="\t")) == [{"a": "1", "b": "2"}]
    assert rows_of(csv_parse('a|b\n"x|y"|z\n', delimiter="|")) == [{"a": "x|y", "b": "z"}]


def test_type_inference_is_opt_in():
    text = "i,f,b,s,e\n42,1.5,true,hello,\n-7,-.5,false,007x,\n"
    plain = csv_parse(text).value.items[0]
    assert all(isinstance(v, Str) for _, v in plain.items)
    typed = csv_parse(text, infer=True).value.items
    d = {k.text: v for k, v in typed[0].items}
    assert d["i"] == Int(42) and d["f"] == Float(1.5) and d["b"] == Bool(True) and d["s"] == Str("hello") and d["e"] == Str("")
    d2 = {k.text: v for k, v in typed[1].items}
    assert d2["i"] == Int(-7) and d2["f"] == Float(-0.5) and d2["b"] == Bool(False) and d2["s"] == Str("007x")


def test_csv_errors_carry_codes_and_positions():
    assert code(csv_parse('a,b\n1,"oops\n2,3\n')) == ("csv_unterminated_quote", 2, 3)
    assert code(csv_parse('a,b\n1,x"y\n'))[0] == "csv_unexpected_quote"
    assert code(csv_parse('a,b\n"x"y,2\n')) == ("csv_text_after_quote", 2, 4)
    assert code(csv_parse("a,b\n1,2,3\n")) == ("csv_ragged_row", 2, 1)
    assert code(csv_parse("a,b\n1\n"))[0] == "csv_ragged_row"
    assert code(csv_parse("a,b,a\n1,2,3\n"))[0] == "csv_duplicate_header"
    assert code(csv_parse("x,y\n1,2\n3,4,5\n", header=False))[0] == "csv_ragged_row"
    for bad in (123, None, b"a,b"):
        assert code(csv_parse(bad))[0] == "csv_bad_type"
    for d in ("", ",,", '"', "\n", 5):
        assert code(csv_parse("a,b", delimiter=d))[0] == "csv_bad_delimiter"
    assert code(csv_parse("a", ragged="skip"))[0] == "csv_bad_option"


def test_ragged_pad_fills_short_rows_but_still_rejects_long_ones():
    assert rows_of(csv_parse("a,b,c\n1\n1,2\n", ragged="pad")) == [{"a": "1", "b": "", "c": ""}, {"a": "1", "b": "2", "c": ""}]
    assert code(csv_parse("a,b\n1,2,3\n", ragged="pad"))[0] == "csv_ragged_row"


# ================================================================== CSV: emitting & round trip
def test_emit_quotes_only_when_needed_and_uses_crlf_by_default():
    rows = List((wmap([(S("a"), S("plain")), (S("b"), S("x,y")), (S("c"), S('q"q')), (S("d"), S("l1\nl2"))]),))
    out = csv_emit(rows).value.text
    assert out == 'a,b,c,d\r\nplain,"x,y","q""q","l1\nl2"\r\n'
    assert csv_emit(rows, newline="\n").value.text.count("\r") == 0


def test_emit_columns_missing_keys_and_scalar_formatting():
    rows = List((wmap([(S("n"), Int(1)), (S("f"), Float(2.5)), (S("t"), Bool(True))]), wmap([(S("n"), Int(2))])))
    assert csv_emit(rows, columns=["n", "f", "t", "extra"]).value.text == "n,f,t,extra\r\n1,2.5,true,\r\n2,,,\r\n"
    assert csv_emit(rows).value.text.splitlines()[0] == "f,n,t"                      # default: sorted union of keys
    assert code(csv_emit(rows, columns=["n"]))[0] == "csv_bad_option"
    assert code(csv_emit(rows, columns=["n", "n", "f", "t"]))[0] == "csv_bad_option"


def test_emit_list_rows_and_error_cases():
    assert csv_emit(List((List((S("a"), Int(1))), List((S("b"), Int(2)))))).value.text == "a,1\r\nb,2\r\n"
    assert csv_emit(List(())).value == S("")
    for bad in (List((List((S("a"),)), List((S("b"), S("c"))))), List((S("x"),)), S("x"),
                List((wmap([(S("a"), S("1"))]), List((S("2"),)))), List((wmap([(S("a"), List(()))]),)),
                List((wmap([(S("a"), Float(float("inf")))]),))):
        assert not csv_emit(bad).ok
    assert code(csv_emit(List(()), delimiter="\n"))[0] == "csv_bad_delimiter"
    assert code(csv_emit(List(()), newline="\r"))[0] == "csv_bad_option"


def test_single_column_empty_values_survive_a_round_trip():
    rows = List((wmap([(S("only"), S(""))]), wmap([(S("only"), S("x"))]), wmap([(S("only"), S(""))])))
    text = csv_emit(rows).value.text
    assert text == 'only\r\n""\r\nx\r\n""\r\n'
    assert csv_parse(text).value == rows


CELL_ALPHABET = ['a', 'b', ' ', ',', '"', '\n', '\r', '\r\n', ';', 'é', '€', '\t', "'", '=', '1', '']


def random_table(rnd, header=True):
    ncols = rnd.randint(1, 5)
    cols = [f"c{i}" for i in range(ncols)]
    cells = lambda: "".join(rnd.choice(CELL_ALPHABET) for _ in range(rnd.randint(0, 6)))
    return cols, [[cells() for _ in range(ncols)] for _ in range(rnd.randint(1, 8))]


def test_round_trip_property_on_adversarial_cells():
    rnd = random.Random(97)
    for _ in range(400):
        cols, data = random_table(rnd)
        rows = List(tuple(wmap([(S(c), S(v)) for c, v in zip(cols, row)]) for row in data))
        for delim in (",", ";", "\t"):
            text = csv_emit(rows, delimiter=delim, columns=cols).value.text
            back = csv_parse(text, delimiter=delim)
            assert back.ok and back.value == rows, (delim, data)


def test_agrees_with_pythons_csv_module_in_both_directions():
    rnd = random.Random(4180)
    for _ in range(300):
        cols, data = random_table(rnd)
        rows = List(tuple(wmap([(S(c), S(v)) for c, v in zip(cols, row)]) for row in data))
        mine = csv_emit(rows, columns=cols).value.text
        theirs = list(csv.reader(io.StringIO(mine, newline="")))                      # their parser reads my output
        assert theirs == [cols] + data, data
        buf = io.StringIO(newline="")
        w = csv.writer(buf)                                                            # my parser reads their output
        w.writerow(cols); w.writerows(data)
        back = csv_parse(buf.getvalue())
        assert back.ok and back.value == rows, data


def test_file_helpers_round_trip_and_report_io_errors(tmp_path):
    rows = List((wmap([(S("k"), S("v1")), (S("z"), S("é"))]), wmap([(S("k"), S("v2")), (S("z"), S("a,b"))])))
    p = tmp_path / "t.csv"
    w = df.csv_write_file(p, rows)
    assert w.ok and w.value == Int(p.stat().st_size)
    assert df.csv_read_file(p).value == rows
    assert code(df.csv_read_file(tmp_path / "nope.csv"))[0] == "io_not_found"
    bad = tmp_path / "bin.csv"; bad.write_bytes(b"a,b\n\xff\xfe,1\n")
    assert code(df.csv_read_file(bad))[0] == "io_not_utf8"
    assert code(df.csv_write_file(tmp_path / "no" / "dir" / "x.csv", rows))[0] == "io_error"
    assert not df.csv_write_file(p, S("not rows")).ok


# ================================================================== TOML: parsing
SAMPLE = '''
# a configuration
title = "Whisper \\u00e9"
enabled = true
retries = 0xF_F
ratio = 6.626e-34
big = 1_000_000
inf_ = inf
nums = [1, 2.5, "mixed", [true, false]]
when = 1979-05-27T07:32:00Z
local = 1979-05-27T07:32:00
day = 1979-05-27
clock = 07:32:00.5
multi = """
line one
line two"""
literal = 'C:\\path\\no\\escape'
"quoted key" = 1
a.b.c = "dotted"

[owner]
name = "Tom"
dob = 1979-05-27T07:32:00-08:00

[database]
ports = [ 8000, 8001, 8002 ]
limits = { max = 5, min = 1 }

[[servers]]
name = "alpha"
ip = "10.0.0.1"

[[servers]]
name = "beta"
ip = "10.0.0.2"
[servers.meta]
tags = ["x", "y"]
'''


def test_toml_sample_parses_to_the_expected_whisper_values():
    r = toml_parse(SAMPLE)
    assert r.ok and isinstance(r.value, Map)
    d = {k.text: v for k, v in r.value.items}
    assert d["title"] == Str("Whisper é") and d["enabled"] == Bool(True) and d["retries"] == Int(255)
    assert d["big"] == Int(1_000_000) and d["ratio"] == Float(6.626e-34) and d["inf_"] == Float(float("inf"))
    assert d["nums"] == List((Int(1), Float(2.5), Str("mixed"), List((Bool(True), Bool(False)))))
    assert d["when"] == toml_datetime("offset-date-time", "1979-05-27T07:32:00Z")
    assert d["local"] == toml_datetime("local-date-time", "1979-05-27T07:32:00")
    assert d["day"] == toml_datetime("local-date", "1979-05-27")
    assert d["clock"] == toml_datetime("local-time", "07:32:00.500000")
    assert d["multi"] == Str("line one\nline two") and d["literal"] == Str("C:\\path\\no\\escape")
    assert d["quoted key"] == Int(1)
    assert from_value(d["a"]) == {"b": {"c": "dotted"}}
    assert from_value(d["owner"])["dob"] == "1979-05-27T07:32:00-08:00"
    assert from_value(d["database"]) == {"ports": [8000, 8001, 8002], "limits": {"max": 5, "min": 1}}
    servers = d["servers"].items
    assert [from_value(s)["name"] for s in servers] == ["alpha", "beta"]
    assert from_value(servers[1])["meta"] == {"tags": ["x", "y"]}


def test_toml_value_equals_the_independent_tomllib_decoding():
    assert toml_parse(SAMPLE).value == to_value(tomllib.loads(SAMPLE))


def test_toml_errors_have_codes_and_positions():
    c, line, col = code(toml_parse("a = 1\nb = \n"))
    assert c == "toml_syntax" and line == 2 and col >= 1
    c, line, _ = code(toml_parse("a = 1\na = 2\n"))
    assert c == "toml_duplicate" and line == 2
    assert code(toml_parse('[t]\nx = 1\n[t]\ny = 2\n'))[0] == "toml_duplicate"
    assert code(toml_parse("x = [1, 2"))[0] == "toml_syntax"
    for bad in (None, 5, b"a = 1"):
        assert code(toml_parse(bad))[0] == "toml_bad_type"
    assert toml_parse("").value == Map(())


# ================================================================== TOML: emitting & round trip
def test_emit_layout_scalars_then_tables_then_arrays_of_tables():
    doc = to_value({"zeta": 1, "alpha": "x", "t": {"inner": True, "deep": {"k": [1, 2]}},
                    "arr": [{"n": 1}, {"n": 2, "sub": {"s": "v"}}], "list": [1, 2]})
    text = toml_emit(doc).value.text
    assert text == ('alpha = "x"\nlist = [1, 2]\nzeta = 1\n\n[t]\ninner = true\n\n[t.deep]\nk = [1, 2]\n\n'
                    '[[arr]]\nn = 1\n\n[[arr]]\nn = 2\n\n[arr.sub]\ns = "v"\n')
    assert tomllib.loads(text) == {"zeta": 1, "alpha": "x", "t": {"inner": True, "deep": {"k": [1, 2]}},
                                   "arr": [{"n": 1}, {"n": 2, "sub": {"s": "v"}}], "list": [1, 2]}


def test_emit_quotes_keys_escapes_strings_and_handles_special_floats():
    nasty = 'tab\t nl\n quote" back\\ bell\x07 del\x7f é €'
    doc = to_value({"k e y": nasty, "dotted.key": 1, "": 2, "ünï": 3, "f": [float("inf"), float("-inf"), -0.0, 1e20, 1.5e-9]})
    text = toml_emit(doc).value.text
    back = tomllib.loads(text)
    assert back["k e y"] == nasty and back["dotted.key"] == 1 and back[""] == 2 and back["ünï"] == 3
    assert back["f"][:2] == [float("inf"), float("-inf")] and back["f"][2:] == [-0.0, 1e20, 1.5e-9]
    assert math.copysign(1, back["f"][2]) == -1
    nan = toml_emit(wmap([(S("n"), Float(float("nan")))])).value.text
    assert nan == "n = nan\n" and math.isnan(tomllib.loads(nan)["n"])


def test_emit_empty_containers_and_nested_inline_cases():
    doc = to_value({"e": {}, "ea": [], "mixed": [1, "a", [2, {"x": 1}]], "tabs": {"a": {}}})
    text = toml_emit(doc).value.text
    assert tomllib.loads(text) == {"e": {}, "ea": [], "mixed": [1, "a", [2, {"x": 1}]], "tabs": {"a": {}}}
    assert toml_emit(Map(())).value == S("")


def test_datetimes_survive_as_datetimes_not_strings():
    doc = toml_parse("a = 1979-05-27T07:32:00Z\nb = 1979-05-27\nc = 07:32:00\nd = 1979-05-27T07:32:00.123456+01:00\ne = 1979-05-27 07:32:00\n").value
    text = toml_emit(doc).value.text
    back = tomllib.loads(text)
    import datetime as dt
    assert isinstance(back["a"], dt.datetime) and isinstance(back["b"], dt.date) and isinstance(back["c"], dt.time)
    assert back["d"].utcoffset() == dt.timedelta(hours=1) and back["e"].tzinfo is None
    assert toml_parse(text).value == doc
    assert code(toml_emit(wmap([(S("x"), toml_datetime("local-date", "1979-13-45"))])))[0] == "toml_bad_value"
    assert code(toml_emit(wmap([(S("x"), toml_datetime("local-date", "yesterday"))])))[0] == "toml_bad_value"


def test_emit_rejects_what_toml_cannot_express():
    cases = [
        (wmap([(S("i"), Int(2 ** 63))]), "toml_int_range"), (wmap([(S("i"), Int(-2 ** 63 - 1))]), "toml_int_range"),
        (wmap([(Int(1), S("v"))]), "toml_bad_key"), (wmap([(S("s"), S("lone \ud800 surrogate"))]), "toml_bad_value"),
        (wmap([(S("o"), df.Result(True, S("x")))]), "toml_bad_value"), (S("not a map"), "toml_bad_type"),
        (List(()), "toml_bad_type"),
    ]
    for value, want in cases:
        assert code(toml_emit(value))[0] == want, want
    assert toml_emit(wmap([(S("i"), Int(2 ** 63 - 1)), (S("j"), Int(-2 ** 63))])).ok


def random_toml_value(rnd, depth=0):
    kinds = ["int", "str", "bool", "float", "date"] + (["list", "map"] * 2 if depth < 3 else [])
    k = rnd.choice(kinds)
    if k == "int":
        return rnd.choice([0, 1, -1, 255, 2 ** 40, -2 ** 62, rnd.randint(-10 ** 6, 10 ** 6)])
    if k == "str":
        return "".join(rnd.choice('ab Z0"\\\n\t é€{}[]=#.,\'') for _ in range(rnd.randint(0, 12)))
    if k == "bool":
        return rnd.random() < .5
    if k == "float":
        return rnd.choice([0.5, -2.25, 1e10, 3.14159, 1e-7, float("inf"), -float("inf"), 123456.789])
    if k == "date":
        import datetime as dt
        return rnd.choice([dt.date(2020, 2, 29), dt.time(12, 30, 5), dt.datetime(2001, 1, 2, 3, 4, 5),
                           dt.datetime(2001, 1, 2, 3, 4, 5, tzinfo=dt.timezone.utc)])
    if k == "list":
        if rnd.random() < .5:
            return [random_toml_value(rnd, depth + 1) for _ in range(rnd.randint(0, 4))]
        return [random_toml_map(rnd, depth + 1) for _ in range(rnd.randint(1, 3))]
    return random_toml_map(rnd, depth + 1)


def random_toml_map(rnd, depth=0):
    keys = ["a", "b", "c", "d-e", "f_g", "key with space", "dotted.key", "ünï", "", "1", "true", '"q"']
    return {k: random_toml_value(rnd, depth) for k in rnd.sample(keys, rnd.randint(0, 6))}


def test_round_trip_property_on_random_documents_against_tomllib():
    rnd = random.Random(1_0_97)
    for i in range(500):
        pydoc = random_toml_map(rnd)
        value = to_value(pydoc)
        emitted = toml_emit(value)
        assert emitted.ok, (i, pydoc)
        text = emitted.value.text
        assert tomllib.loads(text) == pydoc, (i, text)                 # a real TOML parser accepts it and agrees
        again = toml_parse(text)
        assert again.ok and again.value == value, (i, text)             # our own parse(emit(v)) == v
        assert toml_emit(again.value).value.text == text                # emission is a fixed point


def test_emission_is_deterministic_and_order_independent():
    a = wmap([(S("b"), Int(1)), (S("a"), Int(2))])
    b = wmap([(S("a"), Int(2)), (S("b"), Int(1))])
    assert toml_emit(a).value == toml_emit(b).value


def test_toml_file_helpers(tmp_path):
    doc = toml_parse(SAMPLE).value
    p = tmp_path / "c.toml"
    assert df.toml_write_file(p, doc).ok
    assert df.toml_read_file(p).value == doc
    assert code(df.toml_read_file(tmp_path / "missing.toml"))[0] == "io_not_found"
    p.write_text("a = = 1", encoding="utf-8")
    assert code(df.toml_read_file(p))[0] == "toml_syntax"
    assert not df.toml_write_file(tmp_path / "x.toml", S("nope")).ok


def test_value_conversions():
    assert to_value({"a": [1, True, 1.5, "s"]}) == wmap([(S("a"), List((Int(1), Bool(True), Float(1.5), S("s"))))])
    assert from_value(to_value({"a": [1, {"b": "c"}]})) == {"a": [1, {"b": "c"}]}
    with pytest.raises(df._Fail):
        to_value(object())
    with pytest.raises(df._Fail):
        from_value(Struct("Other", ()))


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("WHISP-097 PASS: CSV and TOML parse/emit as Result and round-trip")
    raise SystemExit(rc)
