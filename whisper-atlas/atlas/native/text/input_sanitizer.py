"""Canonicalize human prompt text while preserving multilingual content."""
from __future__ import annotations

import argparse
import sys
import unicodedata
import unittest
from dataclasses import dataclass

_LAYOUT = {"\t", "\n"}
_BIDI = frozenset(chr(cp) for cp in (
    0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A),
))


@dataclass(frozen=True)
class SanitizedInput:
    text: str
    controls_removed: int
    bidi_removed: int
    normalized_line_endings: int
    changed_by_nfc: bool


def sanitize_input(value: str, *, strip_bidi: bool = False, max_utf8_bytes: int | None = None) -> SanitizedInput:
    """Apply NFC to prompt text, not NFKC, and strip C0/C1 controls except LF/TAB.

    Bidi formatting is retained unless explicitly requested for a context like
    logs. Joiners and variation selectors are retained even in that mode.
    Apply this to free text, not raw JSON, tool arguments, or code identifiers.
    """
    if not isinstance(value, str):
        raise TypeError("Prompt must be a string")
    if max_utf8_bytes is not None and (type(max_utf8_bytes) is not int or max_utf8_bytes < 0):
        raise ValueError("max_utf8_bytes must be a nonnegative integer")
    line_endings = value.count("\r")
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = []
    controls_removed = bidi_removed = 0
    for index, character in enumerate(value):
        category = unicodedata.category(character)
        if category == "Cs":
            raise ValueError(f"Unpaired Unicode surrogate at character offset {index}")
        if category == "Cc" and character not in _LAYOUT:
            controls_removed += 1
        elif strip_bidi and character in _BIDI:
            bidi_removed += 1
        else:
            cleaned.append(character)
    text = "".join(cleaned)
    normalized = unicodedata.normalize("NFC", text)
    if max_utf8_bytes is not None and len(normalized.encode("utf-8")) > max_utf8_bytes:
        raise ValueError(f"Sanitized prompt exceeds {max_utf8_bytes} UTF-8 bytes")
    return SanitizedInput(normalized, controls_removed, bidi_removed, line_endings, normalized != text)


class SanitizerTests(unittest.TestCase):
    def test_strips_controls_and_normalizes_without_nfkc_folding(self):
        result = sanitize_input("Cafe\u0301\r\nA\rB\tC\x00\x7f\x85\uff11")
        self.assertEqual(result.text, "Caf\u00e9\nA\nB\tC\uff11")
        self.assertEqual(result.controls_removed, 3)
        self.assertEqual(result.normalized_line_endings, 2)
        self.assertTrue(result.changed_by_nfc)
        self.assertEqual(sanitize_input(result.text), SanitizedInput(result.text, 0, 0, 0, False))

    def test_bidi_policy_preserves_joiners_and_variation_selectors(self):
        text = "\u2067\u0627\u2069 \U0001f469\u200d\U0001f4bb \u2764\ufe0f"
        self.assertEqual(sanitize_input(text).text, text)
        result = sanitize_input(text, strip_bidi=True)
        self.assertEqual(result.bidi_removed, 2)
        self.assertEqual(result.text, "\u0627 \U0001f469\u200d\U0001f4bb \u2764\ufe0f")

    def test_limits_count_utf8_bytes_and_reject_invalid_unicode(self):
        self.assertEqual(sanitize_input("e\u0301", max_utf8_bytes=2).text, "\u00e9")
        with self.assertRaisesRegex(ValueError, "UTF-8 bytes"):
            sanitize_input("\u00e9", max_utf8_bytes=1)
        with self.assertRaisesRegex(ValueError, "surrogate"):
            sanitize_input("good\ud800")
        with self.assertRaises(ValueError):
            sanitize_input("", max_utf8_bytes=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdin", action="store_true", help="sanitize UTF-8 stdin and write UTF-8 stdout")
    parser.add_argument("--strip-bidi", action="store_true")
    parser.add_argument("--max-utf8-bytes", type=int)
    args = parser.parse_args(argv)
    if args.stdin:
        try:
            text = sys.stdin.buffer.read().decode("utf-8")
            result = sanitize_input(text, strip_bidi=args.strip_bidi, max_utf8_bytes=args.max_utf8_bytes)
            sys.stdout.buffer.write(result.text.encode("utf-8"))
        except ValueError as exc:
            print(f"Input sanitizer: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.strip_bidi or args.max_utf8_bytes is not None:
        parser.error("--strip-bidi and --max-utf8-bytes require --stdin")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SanitizerTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_108_R2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
