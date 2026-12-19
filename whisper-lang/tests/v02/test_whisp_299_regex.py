"""Executable std.regex acceptance: actual captures, substitutions and errors."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.stdlib import regex_lib as regex
from whisper_lang.vm.values import Int, List, Map, Option, Result, Str


def native(value):
    if isinstance(value, Str):
        return value.text
    if isinstance(value, Int):
        return value.n
    if isinstance(value, Option):
        return None if value.value is None else native(value.value)
    if isinstance(value, List):
        return [native(item) for item in value.items]
    if isinstance(value, Map):
        return {native(key): native(item) for key, item in value.items}
    raise TypeError(type(value))


def good(result):
    assert isinstance(result, Result) and result.ok, result
    return native(result.value)


def test_match_unicode_named_optional_captures_and_no_match():
    record = good(regex.match(Str(r"(?P<word>[a-z]+)(\d+)?"), Str("\u03bb abc!")))
    assert record == {"start": 2, "end": 5, "text": "abc", "groups": ["abc", None],
                      "named": {"word": "abc"}}
    assert good(regex.match(r"\d+", "nothing")) is None


def test_all_matches_retain_captures_and_empty_match_progress():
    records = good(regex.find_all(r"(?P<n>\d+)", "x12 y3"))
    assert [(m["start"], m["text"], m["named"]["n"]) for m in records] == [(1, "12", "12"), (5, "3", "3")]
    assert [m["start"] for m in good(regex.find_all("", "ab"))] == [0, 1, 2]
    assert good(regex.find_all("z", "abc")) == []


def test_replace_backreferences_limits_and_explicit_errors():
    assert good(regex.replace(r"(?P<key>\w+)=(\d+)", "a=12 b=7", r"\g<key>:\2", Int(1))) == "a:12 b=7"
    assert good(regex.replace("x", "xx", "z")) == "zz"
    assert good(regex.replace("q", "xx", "z")) == "xx"
    for replacement in (r"\2", r"\g<missing>"):
        result = regex.replace("(a)", "a", replacement)
        assert not result.ok and native(result.value)["code"] == "regex_bad_replacement"
    assert native(regex.replace("a", "a", r"\x").value)["position"] == 0


def test_split_limits_captured_separators_and_optional_groups():
    assert good(regex.split(r"[,;]\s*", "a, b;c", 1)) == ["a", "b;c"]
    assert good(regex.split(r"(,)", "a,b,")) == ["a", ",", "b", ",", ""]
    assert good(regex.split(r"(,)|(;)","a;b")) == ["a", None, ";", "b"]


def test_compile_reusable_methods_and_combined_flags():
    result = regex.compile(Str("^a(.)$"), Int(regex.IGNORECASE | regex.MULTILINE))
    assert result.ok
    compiled = result.value
    assert good(compiled.match("AB\nac"))["text"] == "AB"
    assert [m["groups"] for m in good(compiled.find_all("AB\nac"))] == [["B"], ["c"]]
    assert good(compiled.replace("AB\nac", r"\1")) == "B\nc"
    assert good(compiled.split("AB\nac")) == ["", "B", "\n", "c", ""]
    assert regex.compile(compiled).value is compiled
    assert not regex.match(compiled, "AB", flags=regex.DOTALL).ok


def test_all_operations_wrap_invalid_pattern_and_input_options():
    calls = [lambda p: regex.compile(p), lambda p: regex.match(p, "x"),
             lambda p: regex.find_all(p, "x"), lambda p: regex.replace(p, "x", "y"),
             lambda p: regex.split(p, "x")]
    for call in calls:
        result = call("[")
        assert not result.ok
        error = native(result.value)
        assert error["code"] == "regex_bad_pattern" and error["position"] == 0 and error["message"]
    for result in (regex.compile(7), regex.match("x", 7), regex.compile("x", True),
                   regex.replace("x", "x", "y", -1), regex.split("x", "x", -1),
                   regex.compile("x", 128), regex.compile("x", regex.ASCII | regex.UNICODE)):
        assert not result.ok and native(result.value)["message"]
