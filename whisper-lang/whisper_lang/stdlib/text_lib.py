"""Whisper stdlib: ``std.text`` fuzzy search, slugify, wrap, truncate, pluralize & case conversion (WHISP-337).

Everyday string helpers over Whisper values (``Str``/``Int``/``Float``/``List``/``Map``).  Every function returns a
``Result``: ``Result(True, value)`` or ``Result(False, Map{code, message})``; nothing raises for bad arguments.

* ``levenshtein(a, b, max_distance=None)`` - edit distance (insert/delete/substitute, over code points) with an optional
  cap that lets large comparisons stop early; ``similarity`` is ``1 - distance / max(len)``.
* ``fuzzy_rank(query, candidates, ...)`` - candidates ranked best-first: exact match 1.0, then prefix, then substring, then
  edit-distance similarity; ties keep the original order.  Each hit is ``Map{text, score, distance, index}``.
* ``slugify`` - ASCII URL slugs (accents folded, ``ß`` -> ``ss`` ...), separators collapsed, optional length cap that never
  leaves a dangling separator.
* ``wrap`` / ``truncate`` / ``display_width`` - measured in terminal columns (CJK/fullwidth = 2, combining marks = 0).
* ``pluralize`` / ``format_count`` - English plural rules with irregular and uncountable nouns, case preserved.
* ``snake_case`` / ``kebab_case`` / ``camel_case`` / ``pascal_case``.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Optional

from whisper_lang.vm.values import Float, Int, List, Map, Result, Str, wmap

__all__ = ["levenshtein", "damerau_levenshtein", "similarity", "fuzzy_rank", "fuzzy_best", "slugify", "wrap", "truncate", "display_width", "pluralize",
           "format_count", "snake_case", "kebab_case", "camel_case", "pascal_case", "ok", "err"]


def ok(value: Any) -> Result:
    return Result(True, value)


def err(code: str, message: str) -> Result:
    return Result(False, wmap([(Str("code"), Str(code)), (Str("message"), Str(message))]))


class _Fail(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def _s(v: Any, what: str = "argument") -> str:
    if isinstance(v, Str):
        return v.text
    if isinstance(v, str):
        return v
    raise _Fail("text_bad_type", f"{what} must be Str, got {type(v).__name__}")


def _int(v: Any, what: str, minimum: int = 0) -> int:
    if isinstance(v, Int):
        v = v.n
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
        raise _Fail("text_bad_option", f"{what} must be an integer >= {minimum}")
    return v


def _guard(fn):
    def wrapper(*a, **kw):
        try:
            return ok(fn(*a, **kw))
        except _Fail as exc:
            return err(exc.code, exc.message)
    wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
    return wrapper


# ====================================================================== edit distance & fuzzy search
def _lev(a: str, b: str, cap: Optional[int] = None) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    if cap is not None and len(a) - len(b) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        lo = i
        for j, cb in enumerate(b, 1):
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            cur.append(v)
            lo = min(lo, v)
        if cap is not None and lo > cap:
            return cap + 1
        prev = cur
    return prev[-1]


@_guard
def levenshtein(a: Any, b: Any, max_distance: Any = None) -> Int:
    """Edit distance between two strings; with ``max_distance`` returns ``max_distance + 1`` for anything farther."""
    cap = None if max_distance is None else _int(max_distance, "max_distance")
    return Int(_lev(_s(a, "a"), _s(b, "b"), cap))


def _osa(a: str, b: str) -> int:
    """Optimal-string-alignment (Damerau) distance: insert / delete / substitute / swap two ADJACENT characters."""
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return la or lb
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb]


@_guard
def damerau_levenshtein(a: Any, b: Any) -> Int:
    """Edit distance where swapping two adjacent characters is ONE edit (``recieve`` -> ``receive`` = 1)."""
    return Int(_osa(_s(a, "a"), _s(b, "b")))


@_guard
def similarity(a: Any, b: Any) -> Float:
    x, y = _s(a, "a"), _s(b, "b")
    longest = max(len(x), len(y))
    return Float(1.0 if longest == 0 else 1.0 - _lev(x, y) / longest)


def _score(q: str, cand: str, metric=_lev) -> tuple:
    d = metric(q, cand)
    longest = max(len(q), len(cand)) or 1
    sim = 1.0 - d / longest
    if q == cand:
        return 1.0, d
    if q and cand.startswith(q):
        return 0.90 + 0.09 * (len(q) / len(cand)), d            # 0.90 .. 0.99: longer prefix, closer to the whole word
    if q and q in cand:
        return 0.75 + 0.14 * (len(q) / len(cand)), d            # 0.75 .. 0.89
    return min(sim, 0.74), d


@_guard
def fuzzy_rank(query: Any, candidates: Any, limit: Any = None, threshold: Any = 0.4, ignore_case: bool = True,
               transpositions: bool = True) -> List:
    """Rank ``candidates`` (a ``List`` of ``Str``) against ``query``; only scores >= ``threshold`` are returned.

    ``transpositions=True`` (default) measures distance with adjacent swaps counting as one edit, which is how people
    actually mistype; ``False`` uses plain Levenshtein."""
    q = _s(query, "query")
    if not isinstance(candidates, List):
        raise _Fail("text_bad_type", f"candidates must be a List of Str, got {type(candidates).__name__}")
    if isinstance(threshold, (Int, Float)):
        threshold = threshold.n
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise _Fail("text_bad_option", "threshold must be a number between 0 and 1")
    n_limit = None if limit is None else _int(limit, "limit", 1)
    fold = (lambda x: x.casefold()) if ignore_case else (lambda x: x)
    fq = fold(q)
    metric = _osa if transpositions else _lev
    hits = []
    for i, c in enumerate(candidates.items):
        text = _s(c, f"candidate {i}")
        score, dist = _score(fq, fold(text), metric)
        if score >= threshold:
            hits.append((-score, i, text, dist))
    hits.sort()
    out = [wmap([(Str("text"), Str(t)), (Str("score"), Float(round(-s, 6))), (Str("distance"), Int(d)), (Str("index"), Int(i))])
           for s, i, t, d in hits[:n_limit]]
    return List(tuple(out))


def fuzzy_best(query: Any, candidates: Any, threshold: Any = 0.4, ignore_case: bool = True, transpositions: bool = True) -> Result:
    """The single best candidate as ``Option``-like ``Result``: ``Result(True, Map)`` or ``Result(False, text_no_match)``."""
    r = fuzzy_rank(query, candidates, limit=1, threshold=threshold, ignore_case=ignore_case, transpositions=transpositions)
    if not r.ok:
        return r
    if not r.value.items:
        return err("text_no_match", "no candidate reached the similarity threshold")
    return ok(r.value.items[0])


# ====================================================================== slugify
_TRANSLIT = {"ß": "ss", "æ": "ae", "Æ": "AE", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "œ": "oe", "Œ": "OE",
             "þ": "th", "Þ": "TH", "ð": "d", "Ð": "D", "ı": "i", "ĳ": "ij"}


@_guard
def slugify(text: Any, separator: str = "-", max_length: Any = None, lowercase: bool = True, allow_empty: bool = True) -> Str:
    """ASCII slug: accents folded, anything else non-alphanumeric becomes one ``separator``, no leading/trailing separators."""
    s = _s(text, "text")
    sep = _s(separator, "separator")
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,3}", sep):
        raise _Fail("text_bad_option", "separator must be 1-3 characters from [A-Za-z0-9_-]")
    limit = None if max_length is None else _int(max_length, "max_length", 1)
    folded = "".join(_TRANSLIT.get(ch, ch) for ch in unicodedata.normalize("NFKD", s))
    folded = "".join(ch for ch in unicodedata.normalize("NFKD", folded) if not unicodedata.combining(ch))
    words = re.findall(r"[A-Za-z0-9]+", folded)
    if lowercase:
        words = [w.lower() for w in words]
    if limit is not None:                                   # cut at the last whole word that fits, else hard-cut the first word
        kept, size = [], 0
        for w in words:
            add = len(w) + (len(sep) if kept else 0)
            if size + add > limit:
                if not kept:
                    kept.append(w[:limit])
                break
            kept.append(w); size += add
        words = kept
    slug = sep.join(words)
    if not slug and not allow_empty:
        raise _Fail("text_empty_slug", "nothing in the text survives slugification")
    return Str(slug)


# ====================================================================== display width, wrap, truncate
def _cw(ch: str) -> int:
    if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Cf") or ch in "​‍":
        return 0
    if unicodedata.category(ch) == "Cc":
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _width(s: str) -> int:
    return sum(_cw(c) for c in s)


@_guard
def display_width(text: Any) -> Int:
    """Terminal columns used by ``text`` (CJK/fullwidth/emoji = 2, combining marks and zero-width = 0)."""
    return Int(_width(_s(text, "text")))


def _take(s: str, cols: int) -> tuple:
    """Split into the longest prefix that fits and the remaining text."""
    used = 0
    for i, ch in enumerate(s):
        w = _cw(ch)
        if used + w > cols:
            return s[:i], s[i:]
        used += w
    return s, ""


@_guard
def wrap(text: Any, width: Any = 80, break_long_words: bool = True, indent: str = "", subsequent_indent: str = "") -> List:
    """Word-wrap to ``width`` columns -> ``List`` of lines. Blank lines separate paragraphs and are kept."""
    s = _s(text, "text")
    w = _int(width, "width", 1)
    first, rest = _s(indent, "indent"), _s(subsequent_indent, "subsequent_indent")
    if _width(first) >= w or _width(rest) >= w:
        raise _Fail("text_bad_option", "indent must be narrower than width")
    lines: list = []
    emitted = False                          # has any non-blank line been produced yet? (selects the first-line indent)

    def prefix() -> str:
        return rest if emitted else first

    for para in re.split(r"\n\s*\n", s.strip("\n")):
        words = para.split()
        if not words:
            lines.append("")
            continue
        cur, cur_w = "", 0
        for word in words:
            ww = _width(word)
            while break_long_words and ww > w - _width(prefix()):
                if cur:                                         # make room: close the current line first
                    lines.append(prefix() + cur); emitted = True
                    cur, cur_w = "", 0
                    continue
                head, word = _take(word, w - _width(prefix()))
                if not head:
                    raise _Fail("text_bad_option", "width cannot fit the next character with the requested indent")
                lines.append(prefix() + head); emitted = True
                ww = _width(word)
            if cur and cur_w + 1 + ww > w - _width(prefix()):
                lines.append(prefix() + cur); emitted = True
                cur, cur_w = "", 0
            if word:
                cur, cur_w = (cur + " " + word, cur_w + 1 + ww) if cur else (word, ww)
        if cur:
            lines.append(prefix() + cur); emitted = True
        lines.append("")
    while lines and lines[-1] == "":
        lines.pop()
    return List(tuple(Str(l) for l in lines))


@_guard
def truncate(text: Any, width: Any, ellipsis: str = "…") -> Str:
    """Shorten to at most ``width`` columns, ending with ``ellipsis`` when something was cut."""
    s, w, e = _s(text, "text"), _int(width, "width", 0), _s(ellipsis, "ellipsis")
    if _width(s) <= w:
        return Str(s)
    ew = _width(e)
    if ew > w:
        head, _ = _take(e, w)
        return Str(head)
    head, _ = _take(s, w - ew)
    return Str(head.rstrip() + e if head.rstrip() else e)


# ====================================================================== pluralize
_IRREGULAR = {"child": "children", "man": "men", "woman": "women", "person": "people", "mouse": "mice", "goose": "geese",
              "foot": "feet", "tooth": "teeth", "ox": "oxen", "louse": "lice", "die": "dice", "leaf": "leaves", "knife": "knives",
              "life": "lives", "wife": "wives", "wolf": "wolves", "half": "halves", "shelf": "shelves", "loaf": "loaves",
              "thief": "thieves", "calf": "calves", "elf": "elves", "self": "selves", "scarf": "scarves",
              "potato": "potatoes", "tomato": "tomatoes", "hero": "heroes", "echo": "echoes", "veto": "vetoes",
              "cactus": "cacti", "focus": "foci", "fungus": "fungi", "nucleus": "nuclei", "radius": "radii",
              "analysis": "analyses", "crisis": "crises", "thesis": "theses", "diagnosis": "diagnoses", "basis": "bases",
              "criterion": "criteria", "phenomenon": "phenomena", "index": "indices", "matrix": "matrices", "vertex": "vertices",
              "appendix": "appendices", "datum": "data", "medium": "media", "bacterium": "bacteria", "alumnus": "alumni",
              "photo": "photos", "piano": "pianos", "halo": "halos", "zero": "zeros", "roof": "roofs", "chief": "chiefs",
              "belief": "beliefs", "proof": "proofs", "cliff": "cliffs", "safe": "safes", "giraffe": "giraffes"}
_UNCOUNTABLE = {"sheep", "fish", "deer", "series", "species", "news", "information", "equipment", "money", "rice", "furniture",
                "advice", "luggage", "software", "hardware", "traffic", "knowledge", "music", "water", "evidence", "moose",
                "aircraft", "offspring", "police", "scissors", "pants", "jeans", "clothes", "staff", "feedback", "homework"}


def _plural(word: str) -> str:
    low = word.lower()
    if low in _UNCOUNTABLE:
        return word
    if low in _IRREGULAR:
        out = _IRREGULAR[low]
    elif re.search(r"[^aeiou]y$", low):
        out = low[:-1] + "ies"
    elif re.search(r"(s|x|z|ch|sh)$", low):
        out = low + "es"
    else:
        out = low + "s"
    if word.isupper() and len(word) > 1:
        return out.upper()
    if word[:1].isupper():
        return out[:1].upper() + out[1:]
    return out


@_guard
def pluralize(word: Any, count: Any = 2) -> Str:
    """``word`` unchanged when ``count`` is 1 (or -1), otherwise its English plural; case style is preserved."""
    w = _s(word, "word")
    if not re.fullmatch(r"[A-Za-z][A-Za-z'\-]*", w):
        raise _Fail("text_bad_option", "word must be a single English word of letters")
    n = _count(count)
    return Str(w if abs(n) == 1 else _plural(w))


@_guard
def format_count(count: Any, word: Any) -> Str:
    """``"1 file"`` / ``"3 files"`` / ``"0 files"``."""
    n = _count(count)
    r = pluralize(word, n)
    if not r.ok:
        raise _Fail("text_bad_option", "word must be a single English word of letters")
    shown = str(n) if isinstance(n, int) else (str(int(n)) if n.is_integer() else str(n))
    return Str(f"{shown} {r.value.text}")


def _count(value):
    number = value.n if isinstance(value, (Int, Float)) else value
    if (isinstance(number, bool) or not isinstance(number, (int, float))
            or isinstance(number, float) and not math.isfinite(number)):
        raise _Fail("text_bad_option", "count must be a finite number")
    return number


# ====================================================================== case conversion
def _split_words(s: str) -> list:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    return [w for w in re.split(r"[^A-Za-z0-9]+", s) if w]


@_guard
def snake_case(text: Any) -> Str:
    return Str("_".join(w.lower() for w in _split_words(_s(text, "text"))))


@_guard
def kebab_case(text: Any) -> Str:
    return Str("-".join(w.lower() for w in _split_words(_s(text, "text"))))


@_guard
def pascal_case(text: Any) -> Str:
    return Str("".join(w[:1].upper() + w[1:].lower() for w in _split_words(_s(text, "text"))))


@_guard
def camel_case(text: Any) -> Str:
    p = "".join(w[:1].upper() + w[1:].lower() for w in _split_words(_s(text, "text")))
    return Str(p[:1].lower() + p[1:])


EXPORTS = {name: globals()[name] for name in __all__}


def main() -> int:
    import pytest
    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v02" / "test_whisp_337_text.py"), "-q"])
    if result == 0:
        print("WHISP337_TEXT_OK")
        print("WHISP-337_OK")
        print("PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
