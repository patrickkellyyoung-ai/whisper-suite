"""Behavior and edge-case tests for ecosystem.lsp_complete."""
from __future__ import annotations

import unittest

from whisper_lang.ecosystem.lsp_complete import complete, complete_lsp


class CompletionTests(unittest.TestCase):
    def test_local_symbols_are_contextual_and_prefix_filtered(self):
        source = (
            "fn render(user: String) -> String:\n"
            "    let title: String = user\n"
            "    return ti\n"
        )
        labels = {item.label: item for item in complete(source, 2, 13)}
        self.assertIn("title", labels)
        self.assertEqual(labels["title"].kind, "variable")
        self.assertNotIn("user", labels)  # prefix is `ti`
        self.assertNotIn("return", labels)

    def test_stdlib_module_and_member_completion(self):
        modules = complete("fn f():\n    std.j\n", 1, 9)
        self.assertIn("std.json_lib", {item.label for item in modules})
        members = complete("fn f():\n    std.json_lib.json_re\n", 1, 24)
        self.assertIn("json_read_file", {item.label for item in members})
        self.assertEqual(next(item for item in members if item.label == "json_read_file").kind, "function")

    def test_statement_boundary_contains_real_snippets_and_keywords(self):
        items = complete("fn f():\n    \n", 1, 4)
        by_label = {item.label: item for item in items}
        self.assertEqual(by_label["fn"].kind, "keyword")
        self.assertEqual(by_label["for…"].kind, "snippet")
        self.assertIn("${1:item}", by_label["for…"].insert_text)

    def test_malformed_incomplete_line_keeps_prior_scope_available(self):
        source = "fn f(value: i64) -> i64:\n    let result: i64 = value\n    result.\n"
        labels = {item.label for item in complete(source, 2, 10)}
        self.assertIn("result", labels)

    def test_lsp_shape_and_invalid_bounds(self):
        lsp = complete_lsp("fn f():\n    pri\n", 1, 7)
        item = next(item for item in lsp if item["label"] == "print")
        self.assertEqual(item["kind"], "keyword")
        self.assertEqual(item["insertTextFormat"], 1)
        with self.assertRaises(ValueError):
            complete("", 0, 1)
        with self.assertRaises(ValueError):
            complete("", 0, 0, limit=0)


def main() -> int:
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(CompletionTests))
    if result.wasSuccessful():
        print("LSP_COMPLETION_TESTS_PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
