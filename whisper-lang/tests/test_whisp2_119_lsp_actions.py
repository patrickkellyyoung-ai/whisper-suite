"""Tests for whisper_lang/ecosystem/lsp_actions.py (WHISP2-119-R2).

Covers unused-let and missing-pyimport diagnostics, their false-positive guards
(parameters used with a dot, modules already pyimported, keywords, member access
on locals), the two quick-fixes with their LSP CodeAction shape, the per-line filter,
edit application that is checked by result text, and a clean program with no
diagnostics.

Run:  python -I tests\\test_whisp2_119_lsp_actions.py   (prints WHISP2-119-R2 PASS)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ECO = ROOT / "whisper_lang" / "ecosystem"
if str(ECO) not in sys.path:
    sys.path.insert(0, str(ECO))

import lsp_actions as act  # noqa: E402

URI = "file:///doc.wh"
UNUSED = (
    "fn main() -> i64:\n"
    "    let unused = 5\n"
    "    let total = 3\n"
    "    return total\n"
)
MISSING_IMPORT = (
    "fn main() -> i64:\n"
    "    let total = math.sqrt(9)\n"
    "    return total\n"
)


def codes(source):
    return sorted(d["code"] for d in act.diagnose(source))


class DiagnosticTests(unittest.TestCase):
    def test_unused_let_is_reported_on_its_line(self):
        found = [d for d in act.diagnose(UNUSED) if d["code"] == "unused-let"]
        self.assertEqual([(d["name"], d["line"]) for d in found], [("unused", 1)])

    def test_used_let_is_not_reported(self):
        self.assertNotIn("total", [d["name"] for d in act.diagnose(UNUSED)])

    def test_missing_pyimport_is_reported(self):
        found = [d for d in act.diagnose(MISSING_IMPORT) if d["code"] == "missing-pyimport"]
        self.assertEqual([d["name"] for d in found], ["math"])

    def test_pyimported_module_is_not_reported(self):
        source = "pyimport math\n" + MISSING_IMPORT
        self.assertNotIn("missing-pyimport", codes(source))

    def test_parameter_used_with_a_dot_is_not_reported(self):
        source = "fn size_of(obj) -> i64:\n    return obj.size\n"
        self.assertNotIn("missing-pyimport", codes(source))

    def test_member_access_on_a_local_is_not_reported(self):
        source = "fn main() -> i64:\n    let box = 1\n    return box.size\n"
        self.assertNotIn("missing-pyimport", codes(source))

    def test_keywords_are_not_reported(self):
        self.assertEqual(codes("fn main() -> i64:\n    return 0\n"), [])

    def test_clean_program_has_no_diagnostics(self):
        source = "pyimport math\nfn main() -> i64:\n    let x = math.sqrt(4)\n    return x\n"
        self.assertEqual(act.diagnose(source), [])


class CodeActionTests(unittest.TestCase):
    def test_remove_unused_let_is_a_quickfix_with_a_line_deletion(self):
        actions = act.code_actions(UNUSED, URI)
        removal = [a for a in actions if a["title"] == "Remove unused let unused"]
        self.assertEqual(len(removal), 1)
        self.assertEqual(removal[0]["kind"], "quickfix")
        edit = removal[0]["edit"]["changes"][URI][0]
        self.assertEqual(edit["range"]["start"], {"line": 1, "character": 0})
        self.assertEqual(edit["range"]["end"], {"line": 2, "character": 0})
        self.assertEqual(edit["newText"], "")

    def test_add_pyimport_is_a_quickfix_inserting_at_the_top(self):
        actions = act.code_actions(MISSING_IMPORT, URI)
        add = [a for a in actions if a["title"] == "Add pyimport math"]
        self.assertEqual(len(add), 1)
        edit = add[0]["edit"]["changes"][URI][0]
        self.assertEqual(edit["range"]["start"], {"line": 0, "character": 0})
        self.assertEqual(edit["newText"], "pyimport math\n")

    def test_line_filter_limits_actions_to_that_line(self):
        self.assertEqual([a["title"] for a in act.code_actions(UNUSED, URI, line=1)],
                         ["Remove unused let unused"])
        self.assertEqual(act.code_actions(UNUSED, URI, line=3), [])

    def test_removal_fix_yields_the_expected_text(self):
        edits = [a["edit"]["changes"][URI][0] for a in act.code_actions(UNUSED, URI)
                 if a["title"].startswith("Remove")]
        fixed = act.apply_edits(UNUSED, edits)
        self.assertEqual(fixed, "fn main() -> i64:\n    let total = 3\n    return total\n")

    def test_import_fix_yields_the_expected_text(self):
        edits = [a["edit"]["changes"][URI][0] for a in act.code_actions(MISSING_IMPORT, URI)]
        fixed = act.apply_edits(MISSING_IMPORT, edits)
        self.assertEqual(fixed, "pyimport math\n" + MISSING_IMPORT)

    def test_both_fixes_together_apply_without_corrupting_positions(self):
        source = ("fn main() -> i64:\n"
                  "    let unused = 1\n"
                  "    let total = math.sqrt(4)\n"
                  "    return total\n")
        edits = [a["edit"]["changes"][URI][0] for a in act.code_actions(source, URI)]
        fixed = act.apply_edits(source, edits)
        self.assertEqual(fixed, "pyimport math\nfn main() -> i64:\n"
                                "    let total = math.sqrt(4)\n    return total\n")

    def test_clean_program_has_no_actions(self):
        self.assertEqual(act.code_actions("pyimport math\nfn main() -> i64:\n    return 0\n", URI), [])


class EditApplicationTests(unittest.TestCase):
    def test_empty_edit_list_leaves_text_unchanged(self):
        self.assertEqual(act.apply_edits("abc\n", []), "abc\n")

    def test_insert_at_end_of_file_past_last_line(self):
        edit = {"range": {"start": {"line": 9, "character": 0}, "end": {"line": 9, "character": 0}},
                "newText": "tail\n"}
        self.assertEqual(act.apply_edits("one\ntwo\n", [edit]), "one\ntwo\ntail\n")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-119-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
