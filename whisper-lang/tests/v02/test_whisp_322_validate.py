"""WHISP-322 acceptance: std.validate accepts valid payloads, lists field errors.

Run: python tests/v02/test_whisp_322_validate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.fs import Err, FsError, Ok  # noqa: E402
from whisper_lang.stdlib.validate_lib import (  # noqa: E402
    FieldRule, validate, validate_json, validate_or_errors,
)

SCHEMA = {
    "name": {"type": "str", "min_length": 1, "max_length": 50},
    "age": {"type": "int", "min": 0, "max": 150},
    "email": {"type": "str", "email": True},
    "score": {"type": "float", "min": 0.0, "max": 100.0, "required": False},
    "nick": {"type": "str", "required": False, "default": "anon"},
    "code": {"type": "str", "regex": r"[A-Z]{2}\d{4}"},
    "role": {"type": "str", "choices": ["admin", "user", "guest"]},
}


def codes(result):
    assert isinstance(result, Err), result
    return [(e.field, e.code) for e in result.error.errors]


def test_valid_payload_ok_and_cleaned():
    r = validate({"name": "Ada", "age": 30, "email": "ada@example.com",
                  "score": 9, "code": "AB1234", "role": "admin"}, SCHEMA)
    assert isinstance(r, Ok), r
    v = r.value
    assert v["name"] == "Ada" and v["age"] == 30
    assert v["score"] == 9.0 and isinstance(v["score"], float)  # int coerced to float
    assert v["nick"] == "anon"                                  # default applied
    assert "email" in v


def test_missing_required_listed():
    r = validate({"age": 30}, SCHEMA)
    got = codes(r)
    assert ("name", "required") in got and ("email", "required") in got, got
    assert ("score", "required") not in got  # optional
    # message lists the fields
    msg = str(r.error)
    assert "name" in msg and "email" in msg and "required" in msg


def test_type_min_max_regex_email_choice_errors():
    r = validate({"name": "", "age": -1, "email": "not-an-email",
                  "score": 101.5, "code": "xx", "role": "root"}, SCHEMA)
    got = dict(codes(r))
    assert got["name"] == "min_length", got
    assert got["age"] == "min", got
    assert got["email"] == "email", got
    assert got["score"] == "max", got
    assert got["code"] == "regex", got
    assert got["role"] == "choice", got


def test_bool_is_not_int_and_str_is_not_int():
    r = validate({"name": "Bo", "age": True, "email": "bo@x.io",
                  "code": "ZZ9999", "role": "user"}, SCHEMA)
    assert ("age", "type") in codes(r)
    r2 = validate({"name": "Bo", "age": "30", "email": "bo@x.io",
                   "code": "ZZ9999", "role": "user"}, SCHEMA)
    assert ("age", "type") in codes(r2)


def test_none_rejected_unless_allowed():
    r = validate({"name": None, "age": 1, "email": "a@b.co",
                  "code": "AB0001", "role": "user"}, SCHEMA)
    assert ("name", "none") in codes(r)
    schema = {"note": {"type": "str", "allow_none": True, "required": False}}
    r2 = validate({"note": None}, schema)
    assert isinstance(r2, Ok) and r2.value["note"] is None


def test_unknown_modes():
    base = {"name": "Ada", "age": 1, "email": "a@b.co", "code": "AB0001",
            "role": "user", "surprise": 42}
    r = validate(base, SCHEMA)                       # ignore: pass through
    assert isinstance(r, Ok) and r.value["surprise"] == 42
    r = validate(base, SCHEMA, unknown="strip")
    assert isinstance(r, Ok) and "surprise" not in r.value
    r = validate(base, SCHEMA, unknown="error")
    assert ("surprise", "unknown") in codes(r)


def test_nested_and_list_items():
    schema = {
        "addr": {"type": "dict", "fields": {
            "city": {"type": "str", "required": True},
            "zip": {"type": "str", "regex": r"\d{5}"}}},
        "tags": {"type": "list", "items": {"type": "str", "min_length": 2}},
    }
    ok = validate({"addr": {"city": "X", "zip": "12345"}, "tags": ["ok"]}, schema)
    assert isinstance(ok, Ok), ok
    bad = validate({"addr": {"zip": "abc"}, "tags": ["ok", "x", 7]}, schema)
    got = codes(bad)
    assert ("addr.city", "required") in got, got
    assert ("addr.zip", "regex") in got, got
    assert ("tags[1]", "min_length") in got, got
    assert ("tags[2]", "type") in got, got


def test_shorthand_and_fieldrule_and_minmax_on_strings():
    schema = {"n": "int", "s": FieldRule(type="str", min=2, max=3)}
    assert isinstance(validate({"n": 1, "s": "ab"}, schema), Ok)
    assert codes(validate({"n": 1, "s": "a"}, schema)) == [("s", "min_length")]
    assert codes(validate({"n": 1, "s": "abcd"}, schema)) == [("s", "max_length")]


def test_json_entry_points():
    good = '{"name": "Ada", "age": 30, "email": "a@b.co", "code": "AB1234", "role": "user"}'
    r = validate_json(good, SCHEMA)
    assert isinstance(r, Ok) and r.value["age"] == 30
    bad = validate_json("{not json", SCHEMA)
    assert isinstance(bad, Err) and isinstance(bad.error, FsError)
    assert bad.error.code == "EJSON"
    nonobj = validate_json("[1, 2]", SCHEMA)
    assert isinstance(nonobj, Err) and nonobj.error.errors[0].code == "type"


def test_root_type_and_collect_api():
    r = validate([1, 2], SCHEMA)
    assert codes(r) == [("<root>", "type")]
    cleaned, errors = validate_or_errors({"age": -5}, SCHEMA)
    assert cleaned is None and len(errors) >= 3
    cleaned, errors = validate_or_errors(
        {"name": "A", "age": 1, "email": "a@b.co", "code": "AB0001", "role": "guest"},
        SCHEMA)
    assert errors == [] and cleaned["role"] == "guest"


def test_bad_schema_raises():
    for bad_schema in ({"x": {"type": "uuid"}}, {"x": 42}):
        try:
            validate({"x": 1}, bad_schema)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"expected raise for schema {bad_schema!r}")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-322 PASS: std.validate ({len(tests)} tests) - valid payloads Ok, "
          "field errors listed per rule")
    print("WHISP322_VALIDATE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
