"""Tests for whisper_lang/ecosystem/lsp_nav.py (WHISP2-116-R2).

Covers goto-definition and find-references over `.wh` source: nearest definition
above the cursor and the first-definition fallback, scope-aware references (a
same-named local in another function is not a reference), include_declaration,
member access after a dot, keywords, comments and string literals, cursor between
tokens, out-of-range positions, and the LSP Location and Range shapes.

Run:  python -I tests\\test_whisp2_116_lsp_nav.py   (prints WHISP2-116-R2 PASS)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ECO = ROOT / "whisper_lang" / "ecosystem"
if str(ECO) not in sys.path:
    sys.path.insert(0, str(ECO))

import lsp_nav as nav  # noqa: E402

PROGRAM = (
    "fn square(n) -> i64:\n"        # 0
    "    let total = n * n\n"       # 1
    "    return total\n"            # 2
    "\n"                            # 3
    "fn main() -> i64:\n"           # 4
    "    let total = square(3)\n"   # 5
    "    # total in a comment\n"    # 6
    "    print(\"total\")\n"         # 7
    "    return total\n"            # 8
)


def lines_of(locations):
    return [loc["range"]["start"]["line"] for loc in locations]


class GotoDefinitionTests(unittest.TestCase):
    def test_use_binds_to_the_nearest_let_above_it(self):
        loc = nav.goto_definition(PROGRAM, 8, 12)
        self.assertEqual(loc["range"]["start"], {"line": 5, "character": 8})

    def test_use_in_the_first_function_binds_to_its_own_let(self):
        loc = nav.goto_definition(PROGRAM, 2, 12)
        self.assertEqual(loc["range"]["start"], {"line": 1, "character": 8})

    def test_function_name_jumps_to_its_fn_line(self):
        loc = nav.goto_definition(PROGRAM, 5, 18)
        self.assertEqual(loc["range"], {"start": {"line": 0, "character": 3},
                                        "end": {"line": 0, "character": 9}})

    def test_use_before_any_definition_falls_back_to_the_first(self):
        source = "fn main() -> i64:\n    print(helper)\n    return 0\nfn helper() -> i64:\n    return 1\n"
        loc = nav.goto_definition(source, 1, 12)
        self.assertEqual(loc["range"]["start"]["line"], 3)

    def test_location_has_lsp_uri_and_range_shape(self):
        loc = nav.goto_definition(PROGRAM, 5, 18, uri="file:///x.wh")
        self.assertEqual(loc["uri"], "file:///x.wh")
        self.assertEqual(set(loc["range"]), {"start", "end"})

    def test_keyword_has_no_definition(self):
        self.assertIsNone(nav.goto_definition(PROGRAM, 2, 5))   # `return`

    def test_member_access_is_not_navigated_as_a_local(self):
        source = "fn f() -> i64:\n    let size = 1\n    return obj.size\n"
        self.assertIsNone(nav.goto_definition(source, 2, 15))

    def test_cursor_between_tokens_returns_none(self):
        self.assertIsNone(nav.goto_definition(PROGRAM, 5, 13))  # the space after `total`

    def test_name_with_no_definition_returns_none(self):
        source = "fn f() -> i64:\n    return mystery\n"
        self.assertIsNone(nav.goto_definition(source, 1, 12))


class FindReferencesTests(unittest.TestCase):
    def test_references_are_scope_aware(self):
        # `total` in line 8 belongs to main's let (line 5); line 2 belongs to square's let (line 1).
        refs = nav.find_references(PROGRAM, 1, 9, include_declaration=False)
        self.assertEqual(lines_of(refs), [2])
        refs = nav.find_references(PROGRAM, 5, 9, include_declaration=False)
        self.assertEqual(lines_of(refs), [8])

    def test_include_declaration_adds_the_let(self):
        refs = nav.find_references(PROGRAM, 1, 9, include_declaration=True)
        self.assertEqual(lines_of(refs), [1, 2])

    def test_comments_and_strings_are_not_references(self):
        refs = nav.find_references(PROGRAM, 5, 9)
        self.assertNotIn(6, lines_of(refs))
        self.assertNotIn(7, lines_of(refs))

    def test_function_references_across_the_file(self):
        refs = nav.find_references(PROGRAM, 0, 4, include_declaration=False)
        self.assertEqual(lines_of(refs), [5])

    def test_member_access_is_excluded_from_references(self):
        source = "fn f() -> i64:\n    let size = 1\n    return obj.size + size\n"
        refs = nav.find_references(source, 1, 8, include_declaration=False)
        self.assertEqual(lines_of(refs), [2])

    def test_keyword_has_no_references(self):
        self.assertEqual(nav.find_references(PROGRAM, 2, 5), [])


class PositionTests(unittest.TestCase):
    def test_line_past_end_is_refused(self):
        with self.assertRaises(nav.LspNavError):
            nav.goto_definition(PROGRAM, 99, 0)

    def test_negative_or_past_end_character_is_refused(self):
        with self.assertRaises(nav.LspNavError):
            nav.find_references(PROGRAM, 1, -1)
        with self.assertRaises(nav.LspNavError):
            nav.find_references(PROGRAM, 1, 999)

    def test_tokens_inside_strings_are_ignored_when_listing_identifiers(self):
        tokens = nav._tokens('fn f() -> str:\n    let s = "fn fake"\n    return s\n')
        names = [t.name for t in tokens if t.line == 1]
        self.assertNotIn("fake", names)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-116-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
