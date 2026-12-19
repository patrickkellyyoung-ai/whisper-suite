"""Auto-detect user-introduced persona names in chat (APEX2-017, Pillar 1).

When a user says "call me Kai", "I'm Nova", "let's call her Mira" or
"the new persona is Bram the Bold", the studio should notice it
without a settings dialog. This module extracts candidate persona
names from free-form chat with a confidence score and provenance:

* explicit introduction patterns ("call me X", "my name is X",
  "i am X", "i'm X", "you are X", "your name is X", "let's call
  him/her/them X", "introducing X", "meet X", "the persona is
  called X") are high-confidence;
* quoted names ("call her 'Mira'") are honored;
* bare capitalized sequences are low-confidence candidates;
* common English words, sentence starters, months/days, greetings
  and negations ("don't call me X") are filtered out.

Results feed persona creation (`to_persona_id` slugifies into the
cast room's id space); nothing here seats anyone by itself.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

TOKEN = "APEX2-017_OK"


class NameExtractionError(ValueError):
    pass


@dataclass(frozen=True)
class ExtractedName:
    name: str
    confidence: float            # 0..1
    pattern: str                 # which rule matched
    matched_text: str            # the source fragment that matched
    span: tuple                  # (start, end) in the original message

    def to_dict(self) -> dict:
        return {"name": self.name, "confidence": round(self.confidence, 3),
                "pattern": self.pattern, "matched_text": self.matched_text,
                "span": list(self.span)}


# Words that capitalize easily but are never persona names here.
STOPWORDS = frozenset({
    "i", "im", "you", "the", "a", "an", "it", "this", "that", "hello", "hi",
    "hey", "yes", "no", "okay", "ok", "thanks", "thank", "please", "sorry",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "today", "tomorrow", "yesterday", "now", "just", "really", "very",
    "much", "more", "most", "here", "there", "what", "when", "where",
    "why", "how", "who", "can", "could", "will", "would", "should",
    "not", "and", "but", "or", "if", "then", "so", "also", "well",
    "user", "assistant", "system", "human", "bot", "ai",
})

# A name: 1-3 words — capitalized words (apostrophes/hyphens allowed),
# optionally linked by lowercase particles (the/of/de), optionally
# quoted. The lazy quantifiers + backtracking keep trailing function
# words like "and I" out of the capture.
_WORD = r"[A-Z][A-Za-z'’\-]*"
_PARTICLE = r"(?:the|of|de|van|von)"
# Continuations must be capitalized words (particle+word pairs count
# as one unit); anything else ends the name.
_NAME_BODY = _WORD + r"(?:\s+(?:" + _PARTICLE + r"\s+" + _WORD + r"|" + _WORD + r")){0,2}"
_NAME = r"(?:\"(" + _NAME_BODY + r")\"|'(" + _NAME_BODY + r")'|(" + _NAME_BODY + r"))"

def _ic(head: str) -> re.Pattern:
    """Case-insensitive head only — the name capture stays case-sensitive
    so `and`/`then` etc. cannot be swallowed as name words."""
    return re.compile(r"(?i:" + head + r")\s+" + _NAME)


_PATTERNS: list[tuple[str, re.Pattern, float]] = [
    ("call_me", _ic(r"\bcall\s+me"), 0.95),
    ("my_name_is", _ic(r"\bmy\s+name\s+is"), 0.95),
    ("your_name_is", _ic(r"\byour\s+name\s+is"), 0.9),
    ("you_are", _ic(r"\byou\s+are"), 0.85),
    ("lets_call", _ic(r"\blet'?s\s+call\s+(?:him|her|them|it|the\s+\w+)"), 0.9),
    ("call_them", _ic(r"\bcall\s+(?:him|her|them)"), 0.9),
    ("introducing", _ic(r"\bintroducing"), 0.85),
    ("meet", _ic(r"\bmeet"), 0.8),
    ("called", _ic(r"\b(?:is|be|being)\s+called"), 0.9),
    ("persona_is", _ic(r"\bpersona\s+is"), 0.85),
    ("i_am", _ic(r"\bi\s+am"), 0.8),
    ("im", _ic(r"\bi'?m"), 0.75),
    ("name_here", _ic(r"\bname'?s"), 0.85),
]

_NEGATED = re.compile(
    r"\b(?:don'?t|do\s+not|never|not)\s+(?:\w+\s+){0,2}call\s+me\s+", re.I)

_CAPITALIZED = re.compile(r"\b([A-Z][a-z'’\-]+(?:\s+[A-Z][a-z'’\-]+){0,2})\b")


def _clean_name(raw: str) -> str:
    name = re.sub(r"\s+", " ", raw).strip(" .!?,;:\"'’")
    return name


def _is_plausible(name: str, known: frozenset) -> bool:
    words = name.split()
    if not words or len(words) > 3:
        return False
    lowered = {w.lower().strip("'’") for w in words}
    if lowered <= STOPWORDS:
        return False
    if name.lower() in known:
        return False
    # Single common word (e.g. "Thanks", "Monday") is not a name.
    if len(words) == 1 and words[0].lower() in STOPWORDS:
        return False
    # Names are alphabetic words, no digits.
    if any(not re.fullmatch(r"[A-Za-z'’\-]+", w) for w in words):
        return False
    return True


def extract_names(message: str, *, known_names: Iterable[str] = (),
                  min_confidence: float = 0.5) -> list[ExtractedName]:
    """Extract persona-name candidates from a chat message, best first."""
    if not isinstance(message, str):
        raise NameExtractionError(f"message must be str, got {type(message).__name__}")
    if min_confidence < 0 or min_confidence > 1:
        raise NameExtractionError("min_confidence must be in [0,1]")
    known = frozenset(str(n).lower() for n in known_names)
    results: list[ExtractedName] = []
    seen: dict[str, ExtractedName] = {}

    def consider(name: str, confidence: float, pattern: str, matched_text: str, span):
        cleaned = _clean_name(name)
        if not _is_plausible(cleaned, known):
            return
        key = cleaned.lower()
        existing = seen.get(key)
        if existing is None or confidence > existing.confidence:
            entry = ExtractedName(name=cleaned, confidence=confidence,
                                  pattern=pattern, matched_text=matched_text,
                                  span=span)
            seen[key] = entry
            if existing is not None:
                results[results.index(existing)] = entry
            else:
                results.append(entry)

    # Negated spans: "don't call me X" must never yield X. The span
    # runs to the next comma/semicolon so a following legitimate
    # "call me Y" clause is unaffected.
    negated_spans = []
    for m in _NEGATED.finditer(message):
        end = len(message)
        for sep in (",", ";"):
            idx = message.find(sep, m.end())
            if idx != -1:
                end = min(end, idx)
        negated_spans.append((m.start(), end))

    def is_negated(start: int) -> bool:
        return any(start >= a and start < b for a, b in negated_spans)

    for pattern_name, regex, confidence in _PATTERNS:
        for m in regex.finditer(message):
            group = next((g for g in m.groups() if g), None)
            if group is None:
                continue
            start = m.start(m.groups().index(group) + 1) \
                if group in m.groups() else m.start()
            # locate the group's span properly:
            for gi, g in enumerate(m.groups(), start=1):
                if g == group:
                    start = m.start(gi)
                    break
            if is_negated(start):
                continue
            consider(group, confidence, pattern_name, m.group(0),
                     (start, start + len(group)))

    # Low-confidence fallback: bare capitalized sequences.
    for m in _CAPITALIZED.finditer(message):
        name = m.group(1)
        if is_negated(m.start()):
            continue
        consider(name, 0.35, "capitalized", m.group(0), (m.start(), m.end()))

    results = [r for r in results if r.confidence >= min_confidence]
    results.sort(key=lambda r: (-r.confidence, r.span[0]))
    return results


def primary_name(message: str, *, known_names: Iterable[str] = ()) -> Optional[str]:
    """Best candidate name, or None if nothing clears 0.5 confidence."""
    found = extract_names(message, known_names=known_names, min_confidence=0.5)
    return found[0].name if found else None


def to_persona_id(name: str) -> str:
    """Slugify a display name into the cast room's persona-id space."""
    slug = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    if not slug:
        raise NameExtractionError(f"cannot derive persona id from {name!r}")
    return slug


__all__ = [
    "NameExtractionError", "ExtractedName", "extract_names", "primary_name",
    "to_persona_id", "STOPWORDS", "TOKEN",
]
