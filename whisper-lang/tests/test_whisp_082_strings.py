"""WHISP-082 acceptance tests: UTF-8 strings & text utilities.

Acceptance: "pytest tests/test_whisp_082_strings.py passes Unicode & boundary cases."

Independent references are used wherever one exists: ``str``/``unicodedata`` for codepoint
counting and trim sets, UTF-8/UTF-16 encoders for byte counts, and property checks (round
trips, invariants over seeded random pools of tricky characters) so no expectation is just a
copy of the implementation.
"""
import random
import re
import sys
import unicodedata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python tests/...py` also works

from whisper_lang.stdlib import strings as s
from whisper_lang.stdlib.strings import StrError

# A pool of characters that breaks naive byte/UTF-16/grapheme logic.
POOL = [
    "a", "Z", "0", " ", "\t", "\r", "\n", "e\u0301",                      # plain + combining acute
    "\u00e9", "\u00df", "\u0130", "\u0301", "\u0308",                      # precomposed, sharp s, dotted I
    "\u4e16", "\u754c", "\u3042", "\u3000", "\u00a0", "\u2003", "\u2028",  # CJK, hiragana, unicode spaces
    "\U0001F600", "\U0001F44D", "\U0001F3FD", "\u200d", "\u200b",           # emoji, skin tone, joiners
    "\U0001F468\u200D\U0001F469\u200D\U0001F467",                          # ZWJ family
    "\U0001F1EF", "\U0001F1F5",                                            # regional indicators
    "\u1100", "\u1161", "\u11a8",                                          # Hangul jamo
]


def _random_texts(count, seed=20260882):
    rng = random.Random(seed)
    return ["".join(rng.choice(POOL) for _ in range(rng.randint(0, 12))) for _ in range(count)]


# --------------------------------------------------------------------------- counting / encoding
def test_codepoint_byte_and_utf16_counts_differ_on_astral_text():
    for text in ["", "abc", "\u00e9", "\u4e16\u754c", "\U0001F600", "\U0001F468\u200D\U0001F469\u200D\U0001F467",
                 "h\u00e9llo, \u4e16\u754c \U0001F1EF\U0001F1F5"]:
        assert s.char_count(text) == len(text)
        assert s.utf8_len(text) == len(text.encode("utf-8"))
        assert s.utf16_len(text) == len(text.encode("utf-16-le")) // 2
    # the exact numbers hand-checked for the mixed sample above
    sample = "h\u00e9llo, \u4e16\u754c \U0001F1EF\U0001F1F5"
    assert (s.char_count(sample), s.utf8_len(sample), s.utf16_len(sample)) == (12, 23, 14)
    assert s.utf8_len("\U0001F600") == 4 and s.utf16_len("\U0001F600") == 2


def test_utf8_validity_rejects_lone_surrogates_and_bad_byte_sequences():
    assert s.is_valid_utf8("plain \u00e9 \u4e16") is True
    assert s.is_valid_utf8("abc".encode("utf-8")) is True
    assert s.is_valid_utf8("\ud800") is False                       # lone high surrogate
    assert s.is_valid_utf8("a\udfffb") is False                     # lone low surrogate
    assert s.is_valid_utf8(b"\xff\xfe") is False                    # invalid start byte
    assert s.is_valid_utf8(b"abc\xe4\xb8") is False                 # truncated 3-byte sequence
    assert s.is_valid_utf8(b"\xf0\x9f\x98\x80") is True             # emoji
    with pytest.raises(StrError) as ei:
        s.is_valid_utf8(123)
    assert ei.value.code == "BAD_TYPE"


def test_argument_types_are_rejected_explicitly():
    for bad in (None, 5, b"bytes", ["a"]):
        with pytest.raises(StrError) as ei:
            s.char_count(bad)
        assert ei.value.code == "BAD_TYPE"
    with pytest.raises(StrError) as ei:
        s.split("a,b", 5)                   # sep must be a string or None
    assert ei.value.code == "BAD_TYPE"
    with pytest.raises(StrError) as ei:
        s.split("abc", "")                  # empty separator is meaningless
    assert ei.value.code == "BAD_VALUE"
    with pytest.raises(StrError) as ei:
        s.replace("abc", "", "x")
    assert ei.value.code == "BAD_VALUE"


# ------------------------------------------------------------------------- grapheme clustering
def test_graphemes_keep_flags_zwj_families_skin_tones_and_combining_marks_whole():
    assert s.graphemes("") == []
    assert s.graphemes("abc") == ["a", "b", "c"]
    assert s.graphemes("\U0001F1EF\U0001F1F5") == ["\U0001F1EF\U0001F1F5"]           # one flag, not two RIs
    assert s.graphemes("\U0001F1EF\U0001F1F5\U0001F1FA\U0001F1F8") == [
        "\U0001F1EF\U0001F1F5", "\U0001F1FA\U0001F1F8"]                               # two flags, not four RIs
    assert s.graphemes("e\u0301") == ["e\u0301"]
    assert s.graphemes("\U0001F44D\U0001F3FD") == ["\U0001F44D\U0001F3FD"]           # thumbs up + skin tone
    family = "\U0001F468\u200D\U0001F469\u200D\U0001F467"
    assert s.graphemes(family) == [family]
    assert s.graphemes(family + "!") == [family, "!"]                                # ZWJ eats exactly one base
    assert s.graphemes("a\r\nb") == ["a", "\r\n", "b"]                               # CRLF is one cluster
    assert s.graphemes("\u1100\u1161\u11a8") == ["\u1100\u1161\u11a8"]               # Hangul L+V+T syllable


def test_graphemes_round_trip_and_never_emit_empty_clusters():
    texts = ["", "a", "e\u0301\u0308", "\U0001F1EF\U0001F1F5x", "\r\n\r\n", "\u200d", "a\u200d\U0001F600"]
    texts += _random_texts(300)
    for text in texts:
        clusters = s.graphemes(text)
        assert "".join(clusters) == text                    # lossless
        assert all(cluster != "" for cluster in clusters)   # no empty cluster
    assert s.graphemes("a\u0301\u0302\u0303") == ["a\u0301\u0302\u0303"]


def test_reverse_is_cluster_wise_and_involutive():
    assert s.reverse("") == ""
    assert s.reverse("abc") == "cba"
    assert s.reverse("e\u0301x") == "xe\u0301"              # accent stays on its base letter
    family = "\U0001F468\u200D\U0001F469\u200D\U0001F467"
    assert s.reverse(family + "a") == "a" + family
    flag = "\U0001F1EF\U0001F1F5"
    assert s.reverse(flag + flag) == flag + flag            # flags not split into single RIs
    # Reversing is involutive on well-formed text: a dangling ZWJ or an odd run of regional
    # indicators re-pairs when the string is rebuilt, so those inputs only promise a permutation.
    for text in _random_texts(200):
        assert sorted(s.reverse(text)) == sorted(text)
    for text in ["", "abc", "e\u0301x", "\u4e16\u754c", family + "a", flag + flag, "\U0001F44D\U0001F3FD ok"]:
        assert s.reverse(s.reverse(text)) == text


# ------------------------------------------------------------------- slicing, truncation, width
def test_slice_chars_clamps_and_never_raises():
    text = "h\u00e9llo\U0001F600"
    assert s.slice_chars(text, 0, 5) == "h\u00e9llo"
    assert s.slice_chars(text) == text
    assert s.slice_chars(text, 2) == "llo\U0001F600"
    assert s.slice_chars(text, -5) == text                  # negative start clamps to 0
    assert s.slice_chars(text, 0, 999) == text              # end past the string clamps
    assert s.slice_chars(text, 4, 2) == ""                  # inverted range is empty, not an error
    assert s.slice_chars(text, len(text), None) == ""       # astral char is one code point
    assert s.char_count(s.slice_chars("\U0001F600\U0001F601", 0, 1)) == 1


def test_truncate_respects_cluster_boundaries_and_budget():
    assert s.truncate("abcdef", 10) == "abcdef"             # already fits: untouched, no ellipsis
    assert s.truncate("abcdef", 6) == "abcdef"
    assert s.truncate("abcdef", 4) == "abc\u2026"
    assert s.truncate("abc", 0) == ""
    assert s.truncate("abcdef", 4, ellipsis="") == "abcd"   # empty suffix: pure cut
    assert s.truncate("abcdef", 2, ellipsis="...") == "ab"  # suffix may never blow the budget
    with pytest.raises(StrError) as ei:
        s.truncate("abc", -1)
    assert ei.value.code == "BAD_VALUE"

    # a cluster longer than the remaining budget must be dropped whole, never half-printed
    family = "\U0001F468\u200D\U0001F469\u200D\U0001F467"
    assert s.truncate(family + " tail", 4) == "\u2026"
    assert s.truncate(family + " tail", 8) == family + " t\u2026"   # 5 + " t" = 7, plus the ellipsis
    for text in _random_texts(200):
        cut = s.truncate(text, 6)
        assert s.char_count(cut) <= 6
        if s.char_count(text) <= 6:
            assert cut == text
            continue
        assert not cut.endswith(("\u200d", "\U0001F3FD"))        # no dangling ZWJ / skin tone
        if text.startswith(cut):
            continue
        body = cut[:-1] if cut.endswith("\u2026") else cut
        assert text.startswith(body)                               # always a prefix of the input


def test_display_width_and_padding_count_columns_not_code_points():
    assert s.display_width("") == 0
    assert s.display_width("abc") == 3
    assert s.display_width("\u4e16\u754c") == 4              # wide CJK: two columns each
    assert s.display_width("e\u0301") == 1                   # combining mark adds no column
    assert s.display_width("\U0001F468\u200D\U0001F469\u200D\U0001F467") == 2
    assert s.display_width("a\u200bb") == 2                  # zero-width space

    assert s.pad_left("7", 4) == "   7"
    assert s.pad_right("7", 4, "0") == "7000"
    assert s.pad_left("abc", 2) == "abc"                     # never truncates
    assert s.center("ab", 5, "-") == "-ab--"
    assert s.pad_left("\u4e16", 4) == "  \u4e16"             # pads by columns, not by len()
    assert s.display_width(s.pad_left("\u4e16", 5)) == 5
    with pytest.raises(StrError) as ei:
        s.pad_left("a", 3, "--")
    assert ei.value.code == "BAD_VALUE"


# ---------------------------------------------------------------------------- split and join
def test_split_and_join_round_trip():
    assert s.split("a,b,,c", ",") == ["a", "b", "", "c"]
    assert s.split("a,b,,c", ",", keep_empty=False) == ["a", "b", "c"]
    assert s.split("a,b,c", ",", maxsplit=1) == ["a", "b,c"]
    assert s.split("", ",") == [""]
    assert s.split("  a\t b\nc  ") == ["a", "b", "c"]        # sep=None: whitespace runs
    assert s.split("a b c", None, maxsplit=1) == ["a", "b c"]
    assert s.join([], ",") == ""
    assert s.join(["a"], ",") == "a"
    assert s.join_nonempty(["", "a", "", "b"], "-") == "a-b"
    for text in ["a,b,,c", "\u4e16,\U0001F600,", "", "x"]:
        assert s.join(s.split(text, ","), ",") == text
    with pytest.raises(StrError) as ei:
        s.join(["ok", 3], ",")
    assert ei.value.code == "BAD_TYPE" and "element 1" in ei.value.detail


def test_split_lines_only_breaks_on_cr_lf_and_crlf():
    assert s.split_lines("a\r\nb\rc\nd") == ["a", "b", "c", "d"]
    assert s.split_lines("a\u2028b") == ["a\u2028b"]          # U+2028 is not a line break here
    assert s.split_lines("") == [""]
    assert s.split_lines("trailing\n") == ["trailing", ""]


def test_split_whitespace_uses_the_full_unicode_set():
    assert s.split_whitespace(" \u00a0 a \u3000 b \u2003 ") == ["a", "b"]
    assert s.split_whitespace("\t\n\r\x0b\x0c") == []
    assert s.split_whitespace("") == []
    assert s.split_whitespace("\u4e16 \U0001F600") == ["\u4e16", "\U0001F600"]
    # compare against the independent reference set: str.split()
    for text in _random_texts(120):
        assert s.split_whitespace(text) == text.split()


# ------------------------------------------------------------------------------------ trim
def test_trim_strips_unicode_spaces_on_both_ends_only():
    assert s.trim("\u3000 \u00a0 padded \u2003 ") == "padded"
    assert s.trim("  \t\na  \r\n") == "a"
    assert s.trim("\u00a0") == ""
    assert s.trim("x") == "x"
    assert s.trim(" .x. ", ". ") == "x"                     # explicit char set
    assert s.trim("a\u0301b ", None) == "a\u0301b"
    assert s.trim_start("  ab  ") == "ab  "
    assert s.trim_end("  ab  ") == "  ab"
    assert s.trim_start(".ab.", ".") == "ab."
    assert s.trim_end(".ab.", ".") == ".ab"
    assert s.trim("") == ""


def test_trim_default_matches_the_unicode_space_separator_set():
    separators = [c for c in map(chr, range(0x110000)) if unicodedata.category(c) == "Zs"]
    assert len(separators) >= 17                             # NBSP, OGHAM, EN QUAD.., IDEOGRAPHIC
    for space in separators:
        assert s.trim(space + "x" + space) == "x", hex(ord(space))
    # a zero-width space is NOT whitespace and must survive
    assert s.trim("\u200bx\u200b") == "\u200bx\u200b"


# ------------------------------------------------------------------- replace and searching
def test_replace_is_literal_and_counted():
    assert s.replace("a-b-c", "-", "+") == "a+b+c"
    assert s.replace("a-b-c", "-", "+", 1) == "a+b-c"
    assert s.replace("a.a.a", ".", "?") == "a?a?a"          # no regex interpretation of '.'
    assert s.replace("abc", "x", "y") == "abc"
    assert s.replace("\u4e16\u754c", "\u4e16", "\U0001F30D") == "\U0001F30D\u754c"
    assert s.replace("aaa", "aa", "b") == "ba"              # non-overlapping, left to right


def test_search_predicates_and_index_of():
    text = "Whisper \u4e16\u754c"
    assert s.contains(text, "\u4e16") is True
    assert s.contains(text, "nope") is False
    assert s.starts_with(text, "Whis") is True
    assert s.ends_with(text, "\u754c") is True
    assert s.index_of(text, "\u4e16") == 8
    assert s.index_of("abcabc", "bc", 2) == 4
    assert s.index_of(text, "zzz") is None                  # Option, not -1
    with pytest.raises(StrError) as ei:
        s.contains(text, 5)
    assert ei.value.code == "BAD_TYPE"


# ------------------------------------------------------------------ case folding / comparison
def test_casefold_matches_full_unicode_folding():
    assert s.casefold("Stra\u00dfe") == "strasse"
    assert s.casefold("\u0130stanbul") == "i\u0307stanbul"   # dotted capital I expands
    assert s.casefold("HELLO \u4e16") == "hello \u4e16"
    assert s.equals_ignore_case("STRASSE", "Stra\u00dfe") is True
    assert s.equals_ignore_case("\u4e16", "\u4e16") is True
    assert s.equals_ignore_case("abc", "abd") is False
    for text in _random_texts(60):
        assert s.casefold(text) == text.casefold()


# ------------------------------------------------------------------------------- regex
def test_regex_search_fullmatch_find_all_and_replace():
    url = "https://Example.COM/a?b=1"
    found = s.regex_search(r"https?://([^/?#]+)(/[^?#]*)?", url)
    assert found is not None
    assert (found["start"], found["end"]) == (0, 21)
    assert found["groups"] == ["Example.COM", "/a"]
    assert found["text"] == url[:21]                        # stops before the query string

    assert s.regex_fullmatch(r"\d+", "12345")["text"] == "12345"
    assert s.regex_fullmatch(r"\d+", "12345x") is None       # must cover the whole string
    assert s.regex_search(r"nope", "abc") is None

    hits = s.regex_find_all(r"\b\d+\b", "a 12 b 345 c")
    assert [h["text"] for h in hits] == ["12", "345"]
    assert [h["start"] for h in hits] == [2, 7]

    assert s.regex_replace(r"\s+", "  a \t b  ", " ") == " a b "
    assert s.regex_replace(r"(\w+)@(\w+)", "me@example", r"\2:\1") == "example:me"
    assert s.regex_replace(r"a", "aaa", "b", count=2) == "bba"

    unicode_hit = s.regex_search(r"(\u4e16+)", "x\u4e16\u4e16y")
    assert unicode_hit["text"] == "\u4e16\u4e16"
    assert s.regex_search(r"hello", "HELLO") is None
    assert s.regex_search(r"hello", "HELLO", flags=re.IGNORECASE) is not None
    assert s.regex_search(r"stra\u00dfe", "STRA\u00dfE", flags=re.IGNORECASE) is not None


def test_bad_regex_raises_strerror_not_re_error():
    with pytest.raises(StrError) as ei:
        s.regex_search("(unclosed", "text")
    assert ei.value.code == "BAD_PATTERN"
    with pytest.raises(StrError) as ei:
        s.regex_replace("[", "x", "y")
    assert ei.value.code == "BAD_PATTERN"


def test_regex_match_is_cached_and_reusable():
    first = s.regex_search(r"(\d+)", "v12")
    second = s.regex_search(r"(\d+)", "v99")
    assert first["text"] == "12" and second["text"] == "99"
    assert first is not second                              # fresh result objects, no shared state


# ------------------------------------------------------------------------------- StrView
def test_strview_cursor_is_bounds_checked():
    view = s.StrView("  \U0001F600\U0001F1EF\U0001F1F5z")
    assert view.eof() is False and view.pos == 0
    assert view.skip_whitespace() == 2
    assert view.take_cluster() == "\U0001F600"
    assert view.take(1) == "\U0001F1EF"                     # raw code point is allowed
    assert view.rest() == "\U0001F1F5z"
    assert view.seek(999) == len(view.text) and view.eof()  # clamped, not an error
    assert view.take(3) == ""                               # reading at EOF is empty, not an error
    assert view.take_cluster() is None
    assert view.seek(-4) == 0 and view.peek(1) == " "
    assert "StrView" in repr(view)


# ------------------------------------------------------------------ randomized invariant sweeps
def test_invariants_hold_over_randomized_unicode_text():
    for text in _random_texts(250):
        assert s.char_count(text) == len(text)
        assert s.utf8_len(text) == len(text.encode("utf-8"))
        assert "".join(s.graphemes(text)) == text
        assert sorted(s.reverse(text)) == sorted(text)    # reversal is a permutation of code points
        assert s.slice_chars(text) == text
        assert s.trim(text) == text.strip()
        assert s.split(text, "\u0000") == [text]            # a separator that never occurs
        assert s.display_width(text) >= 0
        assert s.truncate(text, 8) == s.truncate(text, 8)   # deterministic


def test_every_cluster_boundary_is_a_valid_slice_point():
    text = "a\U0001F1EF\U0001F1F5e\u0301\U0001F44D\U0001F3FD\r\n"
    clusters = s.graphemes(text)
    offset = 0
    for cluster in clusters:
        offset += len(cluster)
        assert s.slice_chars(text, 0, offset) + s.slice_chars(text, offset) == text
        assert s.graphemes(s.slice_chars(text, 0, offset))[0] == clusters[0]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("WHISP-082 PASS: UTF-8 byte/code-point counting, UAX #29 clusters, clamped slices, Unicode trim")
    raise SystemExit(rc)
