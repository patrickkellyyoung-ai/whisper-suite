"""Executable acceptance for fuzzy/slug text helpers and strict width boundaries."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.stdlib import text_lib as text
from whisper_lang.stdlib.data_formats import from_value
from whisper_lang.vm.values import Float, Int, List, Str


def good(result):
    assert result.ok, result
    return from_value(result.value)


def test_edit_distance_caps_transpositions_and_stable_fuzzy_ranking():
    assert good(text.levenshtein("kitten", "sitting")) == 3
    assert good(text.levenshtein("kitten", "sitting", max_distance=1)) == 2
    assert good(text.damerau_levenshtein("recieve", "receive")) == 1
    candidates = List(tuple(Str(item) for item in ["catalog", "bobcat", "cut", "cat", "CAT"]))
    rows = good(text.fuzzy_rank("cat", candidates, threshold=0))
    assert [row["text"] for row in rows] == ["cat", "CAT", "catalog", "bobcat", "cut"]
    assert [row["index"] for row in rows[:2]] == [3, 4]
    assert good(text.fuzzy_rank("cat", candidates, limit=2)) == rows[:2]
    assert good(text.fuzzy_best("cat", candidates)) == rows[0]
    assert not text.fuzzy_best("xyz", candidates, threshold=1).ok


def test_slug_transliteration_repeated_separators_and_limits():
    assert good(text.slugify("  H\u00e9llo, W\u00f6rld! \u00df \u00e6 \u0153  ")) == "hello-world-ss-ae-oe"
    assert good(text.slugify("alpha beta gamma", max_length=10)) == "alpha-beta"
    assert good(text.slugify("abcdefgh", max_length=3)) == "abc"
    assert good(text.slugify("One TWO", separator="_", lowercase=False)) == "One_TWO"
    assert good(text.slugify("!!!")) == ""
    assert not text.slugify("!!!", allow_empty=False).ok
    assert not text.slugify("x", separator="/").ok


def test_wrap_real_words_long_words_paragraphs_and_indents():
    assert good(text.wrap("alpha beta", width=5)) == ["alpha", "beta"]
    assert good(text.wrap("abcdefgh", width=3)) == ["abc", "def", "gh"]
    assert good(text.wrap("one\n\ntwo", width=5)) == ["one", "", "two"]
    assert good(text.wrap("one two", width=5, indent=">", subsequent_indent=".")) == [">one", ".two"]
    assert not text.wrap("\u4e2d", width=1).ok
    assert not text.wrap("x", width=1, indent=">").ok


def test_truncate_never_exceeds_width_including_zero_and_wide_ellipsis():
    assert good(text.truncate("abcdef", 5, ellipsis="..")) == "abc.."
    assert good(text.truncate("abcdef", 0)) == ""
    assert good(text.truncate("abcdef", 1, ellipsis="\u4e2d")) == ""
    assert good(text.truncate("\u4e2d\u6587ab", 3, ellipsis=".")) == "\u4e2d."
    for source in ("", "abc", "\u4e2d\u6587", "a\u0301b"):
        for width in range(5):
            for ellipsis in ("", ".", "\u4e2d"):
                shortened = good(text.truncate(source, width, ellipsis))
                assert good(text.display_width(shortened)) <= width


def test_plural_case_conversion_and_nonfinite_count_errors():
    assert good(text.pluralize("city")) == "cities"
    assert good(text.pluralize("Child")) == "Children"
    assert good(text.pluralize("fish", 7)) == "fish"
    assert good(text.pluralize("file", -1)) == "file"
    assert good(text.format_count(Int(3), "file")) == "3 files"
    assert good(text.format_count(10 ** 400, "file")) == str(10 ** 400) + " files"
    for count in (Float(float("nan")), float("inf"), True):
        assert not text.format_count(count, "file").ok
        assert not text.pluralize("file", count).ok
    assert good(text.snake_case("HTTPServer2Value")) == "http_server2_value"
    assert good(text.camel_case("hello_world")) == "helloWorld"
    assert good(text.pascal_case("hello-world")) == "HelloWorld"


def test_bad_arguments_and_actual_whisper_module_import():
    assert not text.levenshtein(None, "x").ok
    assert not text.fuzzy_rank("x", List((Int(1),))).ok
    assert not text.fuzzy_rank("x", List((Str("x"),)), threshold=float("nan")).ok
    from whisper_lang.vm.interpreter import run_source
    assert run_source('''
fn main():
    import text
    let slug = text.slugify("Hello World")
    return slug.value.text
''') == "hello-world"
