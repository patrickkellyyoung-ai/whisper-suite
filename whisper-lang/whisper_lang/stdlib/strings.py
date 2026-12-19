"""Whisper stdlib: UTF-8 strings & text utilities (WHISP-082).

Whisper strings are **UTF-8 byte sequences that are always valid UTF-8**; the reference
runtime stores them as Python ``str`` (one code point per element), which lets us prove the
byte-level guarantees directly.

The rules this module enforces, and that the acceptance tests check against independent
references (``str`` behaviour, ``unicodedata``, and hand-computed byte strings):

* **Code points, not bytes and not UTF-16 units.**  ``char_count`` counts code points,
  ``utf8_len`` counts encoded bytes and ``utf16_len`` counts UTF-16 code units, so a caller
  can never mix the three up: ``"𝕏"`` is one code point, 4 UTF-8 bytes and 2 UTF-16 units.
* **Slicing is code-point indexed and clamped.**  ``slice_chars``/``truncate`` never cut a
  code point in half, and a negative or out-of-range index clamps instead of raising.
  ``truncate`` additionally refuses to split a *grapheme cluster* (an emoji + its skin-tone
  modifier, a base letter + combining marks, a ZWJ family sequence, a flag pair).
* **Grapheme clusters are computed here** (a pragmatic UAX #29 subset: CRLF, Hangul syllables,
  Extend/SpacingMark/ZWJ, regional-indicator pairs, prepend), so ``reverse``, ``truncate``,
  ``display_width`` and ``pop_cluster`` all agree on what "one visible character" is.
* **Whitespace and case are Unicode-aware.**  ``trim`` uses the full Unicode Space_Separator
  set (NBSP, ideographic space, thin space, ...) rather than ASCII ``isspace`` only, and
  ``casefold`` folds ``ß`` -> ``ss`` for case-insensitive comparison.
* **Failures are explicit.**  Bad argument types raise ``StrError`` with a stable ``code``;
  a bad regex raises ``StrError("BAD_PATTERN")`` instead of leaking a ``re.error``.

The Whisper-facing surface is listed in ``EXPORTS`` for the stdlib registry.
"""
from __future__ import annotations

import re
import sys
import unicodedata
from functools import lru_cache
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

__all__ = [
    "StrError", "StrView", "char_count", "utf8_len", "utf16_len", "graphemes", "reverse",
    "slice_chars", "truncate", "display_width", "pad_left", "pad_right", "center",
    "split", "split_lines", "split_whitespace", "join", "join_nonempty",
    "trim", "trim_start", "trim_end", "replace", "contains", "starts_with", "ends_with",
    "index_of", "casefold", "equals_ignore_case", "regex_search", "regex_fullmatch",
    "regex_find_all", "regex_replace", "is_valid_utf8", "EXPORTS",
]

PASS_TOKEN = "WHISP-082 PASS"

# Unicode Space_Separator (Zs) characters plus the classic ASCII whitespace; explicit so a
# native build can mirror the table instead of relying on the host's isspace().
_WS = frozenset(
    "\t\n\x0b\x0c\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008"
    "\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)


class StrError(ValueError):
    """Misuse of a string helper.

    ``code`` is stable: ``BAD_TYPE``, ``BAD_VALUE``, ``BAD_INDEX``, ``BAD_PATTERN``.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.detail = code, message


# --------------------------------------------------------------------------- argument checking
def _text(value: Any, what: str = "value") -> str:
    if isinstance(value, str):
        return value
    raise StrError("BAD_TYPE", f"{what} must be a str, got {type(value).__name__}")


def _int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise StrError("BAD_TYPE", f"{what} must be an int, got {type(value).__name__}")
    return value


# ------------------------------------------------------------------- counting: code points / bytes
def char_count(text: str) -> int:
    """Number of Unicode code points (what ``text.chars`` means in Whisper)."""
    return len(_text(text))


def utf8_len(text: str) -> int:
    """Number of bytes the string occupies when encoded as UTF-8."""
    return len(_text(text).encode("utf-8"))


def utf16_len(text: str) -> int:
    """Number of UTF-16 code units (astral characters such as emoji count as 2)."""
    return len(_text(text).encode("utf-16-le")) // 2


def is_valid_utf8(data: Union[str, bytes, bytearray]) -> bool:
    """True when ``data`` is encodable as UTF-8 (explicit lone-surrogate check for ``str``)."""
    if isinstance(data, str):
        try:
            data.encode("utf-8")
        except UnicodeEncodeError:
            return False
        return True
    if isinstance(data, (bytes, bytearray)):
        try:
            bytes(data).decode("utf-8")
        except UnicodeDecodeError:
            return False
        return True
    raise StrError("BAD_TYPE", f"expected str or bytes, got {type(data).__name__}")


# ------------------------------------------------------------------------------ grapheme clusters
_RI_FIRST, _RI_LAST = 0x1F1E6, 0x1F1FF          # regional indicators (flags come in pairs)
_HANGUL_L, _HANGUL_V, _HANGUL_T = range(0x1100, 0x1160), range(0x1160, 0x11A8), range(0x11A8, 0x1200)


def _is_extend(ch: str) -> bool:
    """Combining marks, variation selectors, emoji modifiers and other Grapheme_Extend chars."""
    cp = ord(ch)
    if cp in (0x200C,):                          # ZWNJ is Extend
        return True
    if 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF:   # variation selectors
        return True
    if 0x1F3FB <= cp <= 0x1F3FF:                 # emoji skin-tone modifiers
        return True
    return unicodedata.category(ch) in ("Mn", "Me")


def _is_spacing_mark(ch: str) -> bool:
    return unicodedata.category(ch) == "Mc"


def _is_control_break(ch: str) -> bool:
    return unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") and ch != "\u200c"


def _is_prepend(ch: str) -> bool:
    cp = ord(ch)
    return 0x0600 <= cp <= 0x0605 or cp in (0x06DD, 0x070F, 0x0890, 0x0891, 0x08E2, 0x110BD)


def graphemes(text: str) -> List[str]:
    """Split into user-perceived characters (UAX #29 subset: CRLF, Hangul, Extend, ZWJ, flags)."""
    s = _text(text)
    if not s:
        return []
    out: List[str] = []
    i, n = 0, len(s)
    while i < n:
        start = i
        ch = s[i]
        i += 1
        if ch == "\r" and i < n and s[i] == "\n":     # GB3: CRLF is one cluster
            out.append(s[start:i + 1])
            i += 1
            continue
        # GB6/7/8: Hangul syllable sequences
        if _HANGUL_L.start <= ord(ch) < _HANGUL_L.stop:
            if i < n and _HANGUL_V.start <= ord(s[i]) < _HANGUL_V.stop:
                i += 1
            if i < n and _HANGUL_T[0] <= ord(s[i]) < _HANGUL_T.stop:
                i += 1
            out.append(s[start:i])
            continue
        if _HANGUL_V.start <= ord(ch) < _HANGUL_V.stop and i < n and _HANGUL_T.start <= ord(s[i]) < _HANGUL_T.stop:
            i += 1
        flag_first = _RI_FIRST <= ord(ch) <= _RI_LAST
        if flag_first and i < n and _RI_FIRST <= ord(s[i]) <= _RI_LAST:   # GB12: pair of RIs
            out.append(s[start:i + 1])
            i += 1
            continue
        # GB9/9a/11: Extend, SpacingMark and ZWJ join to the current cluster; ZWJ also joins the next
        while i < n:
            nxt = s[i]
            if _is_extend(nxt) or _is_spacing_mark(nxt) or _is_prepend(nxt):
                i += 1
                continue
            if nxt == "\u200d":                  # ZWJ: absorb it and one following base
                i += 1
                if i < n and not _is_control_break(s[i]):
                    i += 1
                continue
            break
        out.append(s[start:i])
    return out


def reverse(text: str) -> str:
    """Reverse by grapheme cluster, so combining marks and skin tones stay attached."""
    return "".join(reversed(graphemes(text)))


# ------------------------------------------------------------------------ indexing / slicing / width
def _clamp(index: int, n: int) -> int:
    return 0 if index < 0 else (n if index > n else index)


def slice_chars(text: str, start: int = 0, end: Optional[int] = None) -> str:
    """Code-point slice with clamping (negative start = 0, end past the string = len)."""
    s = _text(text)
    start = _clamp(_int(start, "start"), len(s))
    stop = len(s) if end is None else _clamp(_int(end, "end"), len(s))
    return s[start:stop] if stop > start else ""


def truncate(text: str, max_chars: int, ellipsis: str = "\u2026") -> str:
    """Shorten to at most ``max_chars`` code points *without* splitting a grapheme cluster.

    ``max_chars == 0`` returns ``""``; a string that already fits is returned unchanged; when
    ``len(text) == max_chars`` no ellipsis is added.  The ellipsis itself must fit inside the
    budget, otherwise it is dropped (never exceeded).
    """
    s = _text(text)
    limit = _int(max_chars, "max_chars")
    if limit < 0:
        raise StrError("BAD_VALUE", f"max_chars must be >= 0, got {limit}")
    if len(s) <= limit:
        return s
    suffix = _text(ellipsis, "ellipsis")
    keep = max(0, limit - len(suffix))
    if limit < len(suffix):
        suffix, keep = "", limit
    cut = 0
    for cluster in graphemes(s):
        if cut + len(cluster) > keep:
            break
        cut += len(cluster)
    return s[:cut] + suffix


def _char_width(ch: str) -> int:
    if ch in ("\u200b", "\u200c", "\u200d", "\ufeff"):
        return 0
    if unicodedata.combining(ch) or _is_extend(ch):
        return 0
    if unicodedata.category(ch) in ("Cc", "Cf"):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def display_width(text: str) -> int:
    """Terminal columns the text occupies: wide CJK/emoji count 2, cluster tails count 0."""
    total = 0
    for cluster in graphemes(_text(text)):
        total += _char_width(cluster[0])
    return total


def _pad(text: str, width: int, fill: str, side: str) -> str:
    s = _text(text)
    target = _int(width, "width")
    if len(fill) != 1:
        raise StrError("BAD_VALUE", f"fill must be exactly one character, got {fill!r}")
    shortfall = target - display_width(s)
    if shortfall <= 0:
        return s
    if side == "left":
        return fill * shortfall + s
    if side == "right":
        return s + fill * shortfall
    left = shortfall // 2
    return fill * left + s + fill * (shortfall - left)


def pad_left(text: str, width: int, fill: str = " ") -> str:
    return _pad(text, width, fill, "left")


def pad_right(text: str, width: int, fill: str = " ") -> str:
    return _pad(text, width, fill, "right")


def center(text: str, width: int, fill: str = " ") -> str:
    return _pad(text, width, fill, "center")


# ------------------------------------------------------------------------------- split / join
def split(text: str, sep: Optional[str] = None, maxsplit: int = -1, keep_empty: bool = True) -> List[str]:
    """Literal split; ``sep=None`` splits on runs of Unicode whitespace like ``str.split``."""
    s = _text(text)
    maxsplit = _int(maxsplit, "maxsplit")
    if sep is None:
        parts = s.split(None, maxsplit) if maxsplit >= 0 else s.split()
        return parts
    sep = _text(sep, "sep")
    if sep == "":
        raise StrError("BAD_VALUE", "sep must not be empty (use graphemes() to split into characters)")
    parts = s.split(sep, maxsplit) if maxsplit >= 0 else s.split(sep)
    return parts if keep_empty else [p for p in parts if p]


def split_lines(text: str) -> List[str]:
    """Split on CRLF, CR and LF only (Unicode line separators are *not* line breaks here)."""
    return _text(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")


def split_whitespace(text: str) -> List[str]:
    """Split on runs of Unicode whitespace, dropping empty fields."""
    s = _text(text)
    out, current = [], []
    for ch in s:
        if ch in _WS:
            if current:
                out.append("".join(current))
                current = []
        else:
            current.append(ch)
    if current:
        out.append("".join(current))
    return out


def join(parts: Iterable[str], sep: str = "") -> str:
    """Join strings with ``sep``; a non-string element raises ``StrError("BAD_TYPE")``."""
    sep = _text(sep, "sep")
    items: List[str] = []
    for index, part in enumerate(parts):
        if not isinstance(part, str):
            raise StrError("BAD_TYPE", f"element {index} is {type(part).__name__}, expected str")
        items.append(part)
    return sep.join(items)


def join_nonempty(parts: Iterable[str], sep: str = " ") -> str:
    """Join only the non-empty parts (no doubled separators for missing fields)."""
    return join([p for p in parts if isinstance(p, str) and p != ""], sep)


# ----------------------------------------------------------------------------- trim / replace
def _strip_chars(chars: Optional[str]) -> Optional[frozenset]:
    if chars is None:
        return None
    return frozenset(_text(chars, "chars"))


def trim(text: str, chars: Optional[str] = None) -> str:
    """Strip Unicode whitespace (default) or any of ``chars`` from both ends."""
    s = _text(text)
    if chars is None:
        start, end = 0, len(s)
        while start < end and s[start] in _WS:
            start += 1
        while end > start and s[end - 1] in _WS:
            end -= 1
        return s[start:end]
    return s.strip(_text(chars, "chars"))


def trim_start(text: str, chars: Optional[str] = None) -> str:
    s = _text(text)
    if chars is None:
        start = 0
        while start < len(s) and s[start] in _WS:
            start += 1
        return s[start:]
    return s.lstrip(_text(chars, "chars"))


def trim_end(text: str, chars: Optional[str] = None) -> str:
    s = _text(text)
    if chars is None:
        end = len(s)
        while end > 0 and s[end - 1] in _WS:
            end -= 1
        return s[:end]
    return s.rstrip(_text(chars, "chars"))


def replace(text: str, old: str, new: str, count: int = -1) -> str:
    """Literal replacement (never a regex); ``old == ""`` is rejected instead of interleaving."""
    s = _text(text)
    old = _text(old, "old")
    new = _text(new, "new")
    count = _int(count, "count")
    if old == "":
        raise StrError("BAD_VALUE", "old must not be empty; use regex_replace for zero-width matches")
    return s.replace(old, new) if count < 0 else s.replace(old, new, count)


# --------------------------------------------------------------------------- search / compare
def contains(text: str, needle: str) -> bool:
    return _text(needle, "needle") in _text(text)


def starts_with(text: str, prefix: str) -> bool:
    return _text(text).startswith(_text(prefix, "prefix"))


def ends_with(text: str, suffix: str) -> bool:
    return _text(text).endswith(_text(suffix, "suffix"))


def index_of(text: str, needle: str, start: int = 0) -> Optional[int]:
    """Code-point index of the first occurrence, or ``None`` (Whisper's ``Option``)."""
    s = _text(text)
    found = s.find(_text(needle, "needle"), _int(start, "start"))
    return None if found < 0 else found


def casefold(text: str) -> str:
    """Full Unicode case folding: ``"Straße".casefold() == "strasse"``."""
    return _text(text).casefold()


def equals_ignore_case(a: str, b: str) -> bool:
    """Case-insensitive equality using casefold (so ``ß`` matches ``ss``)."""
    return casefold(a) == casefold(b)


# --------------------------------------------------------------------------------- regex helpers
@lru_cache(maxsize=512)
def _compile(pattern: str, flags: int) -> "re.Pattern":
    try:
        return re.compile(pattern, flags)
    except re.error as exc:
        raise StrError("BAD_PATTERN", f"{pattern!r}: {exc}") from exc


def _pattern(pattern: str, flags: int) -> "re.Pattern":
    return _compile(_text(pattern, "pattern"), _int(flags, "flags"))


def _match_dict(m: "re.Match") -> dict:
    return {"start": m.start(), "end": m.end(), "text": m.group(0),
            "groups": list(m.groups()), "named": dict(m.groupdict())}


def regex_search(pattern: str, text: str, flags: int = 0) -> Optional[dict]:
    """First match anywhere, as ``{start, end, text, groups, named}`` (``None`` if no match)."""
    m = _pattern(pattern, flags).search(_text(text))
    return _match_dict(m) if m else None


def regex_fullmatch(pattern: str, text: str, flags: int = 0) -> Optional[dict]:
    """Match only when the pattern covers the whole string."""
    m = _pattern(pattern, flags).fullmatch(_text(text))
    return _match_dict(m) if m else None


def regex_find_all(pattern: str, text: str, flags: int = 0) -> List[dict]:
    return [_match_dict(m) for m in _pattern(pattern, flags).finditer(_text(text))]


def regex_replace(pattern: str, text: str, replacement: str, count: int = 0, flags: int = 0) -> str:
    """Regex substitution; ``replacement`` may use ``\\1`` / ``\\g<name>`` backreferences."""
    s = _text(text)
    count = _int(count, "count")
    return _pattern(pattern, flags).sub(_text(replacement, "replacement"), s, count=count)


# ------------------------------------------------------------------------------------ StrView
class StrView:
    """A read-only, bounds-checked cursor over a string (used by the VM's string ops)."""

    __slots__ = ("_s", "_pos")

    def __init__(self, text: str, pos: int = 0) -> None:
        self._s = _text(text)
        self._pos = _clamp(_int(pos, "pos"), len(self._s))

    @property
    def text(self) -> str:
        return self._s

    @property
    def pos(self) -> int:
        return self._pos

    def eof(self) -> bool:
        return self._pos >= len(self._s)

    def rest(self) -> str:
        return self._s[self._pos:]

    def peek(self, n: int = 1) -> str:
        return self._s[self._pos:self._pos + max(0, _int(n, "n"))]

    def take(self, n: int) -> str:
        n = max(0, _int(n, "n"))
        chunk = self._s[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk

    def take_cluster(self) -> Optional[str]:
        """Consume exactly one grapheme cluster (``None`` at end of input)."""
        cluster = next(iter(graphemes(self._s[self._pos:self._pos + 8] or "")), None)
        if cluster is None:
            return None
        self._pos += len(cluster)
        return cluster

    def seek(self, pos: int) -> int:
        self._pos = _clamp(_int(pos, "pos"), len(self._s))
        return self._pos

    def skip_whitespace(self) -> int:
        start = self._pos
        while self._pos < len(self._s) and self._s[self._pos] in _WS:
            self._pos += 1
        return self._pos - start

    def __repr__(self) -> str:
        return f"StrView({self._s!r}, pos={self._pos})"


EXPORTS = {
    "char_count": char_count, "utf8_len": utf8_len, "utf16_len": utf16_len,
    "graphemes": graphemes, "reverse": reverse, "slice_chars": slice_chars,
    "truncate": truncate, "display_width": display_width, "split": split, "join": join,
    "trim": trim, "replace": replace, "contains": contains, "starts_with": starts_with,
    "ends_with": ends_with, "casefold": casefold, "regex_search": regex_search,
    "StrView": StrView,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Self-check: run this file directly to exercise the byte/code-point contracts."""
    if hasattr(sys.stdout, "reconfigure"):        # the demo prints non-ASCII; cp1252 consoles would fail
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    text = "h\u00e9llo, \u4e16\u754c \U0001F468\u200D\U0001F469\u200D\U0001F467 \U0001F1EF\U0001F1F5"
    print(f"text        : {text}")
    print(f"code points : {char_count(text)}  utf-8 bytes: {utf8_len(text)}  utf-16 units: {utf16_len(text)}")
    assert char_count(text) != utf8_len(text) and utf16_len(text) > char_count(text)

    clusters = graphemes(text)
    print(f"graphemes   : {len(clusters)} -> {clusters[-3:]}")
    assert clusters[-1] == "\U0001F1EF\U0001F1F5"            # flag = one cluster, not two
    assert clusters[-3] == "\U0001F468\u200D\U0001F469\u200D\U0001F467"   # ZWJ family stays whole

    print(f"reversed    : {reverse('a\u0301b')!r}")
    assert reverse("a\u0301b") == "ba\u0301"

    print(f"sliced      : {slice_chars(text, 0, 5)!r}  width: {display_width(text)}")
    assert slice_chars(text, -3, 99) == text and slice_chars(text, 4, 2) == ""

    print(f"trim        : {trim('\u3000 \u00a0 padded \u2003')!r}")
    assert trim("\u3000 \u00a0 padded \u2003") == "padded"

    domain = "http://Example.COM/path"
    m = regex_search(r"https?://([^/]+)(/.*)?", domain)
    print(f"regex host  : {m['groups'][0]!r}")
    assert m is not None and m["groups"][0] == "Example.COM"

    family = "\U0001F468\u200D\U0001F469\u200D\U0001F467"
    truncated = truncate(family + " tail", 4)
    escaped = truncate("abcdef", 4)
    print(f"truncated   : {truncated!r} (cluster kept whole) and {escaped!r}")
    # 4 code points would fit 3 characters, but the family cluster is 5 long -> no partial cluster
    assert truncated == "\u2026" and escaped == "abc\u2026" and not truncated.endswith("\u200d")

    print(f"casefold    : {casefold('Stra\u00dfe')!r}  equal: {equals_ignore_case('STRASSE', 'Stra\u00dfe')}")
    assert equals_ignore_case("STRASSE", "Stra\u00dfe")

    print(f"join        : {join(split('a,b,,c', ','), '|')!r}")
    assert split("a,b,,c", ",") == ["a", "b", "", "c"] and join_nonempty(["a", "", "b"], "-") == "a-b"

    view = StrView("  42")
    skipped = view.skip_whitespace()
    print(f"view        : skipped {skipped} spaces, took {view.take(2)!r}, past-end take {view.take(5)!r}, eof={view.eof()}")
    assert skipped == 2 and view.take(5) == "" and view.eof()

    print(f"{PASS_TOKEN}: UTF-8 byte/code-point/UTF-16 counting, UAX #29 clusters, clamped slicing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
