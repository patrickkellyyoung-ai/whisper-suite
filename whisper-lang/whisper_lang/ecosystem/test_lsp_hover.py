"""Tests for the LSP v2 hover provider (WHISP2-117). Uses the real Whisper frontend lexer."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lsp_hover as H  # noqa: E402

DOC_SRC = (
    "# Adds two numbers.\n"
    "# Pure.\n"
    "fn add(a: Int, b: Int) -> Int:\n"
    "    return a + b\n"
    "\n"
    "fn main():\n"
    "    let w: Tensor[2, 3] = w0\n"
    "    let x = add(1, 2)\n"
)


def _col(line: str, needle: str) -> int:
    return line.index(needle)


class SignatureTests(unittest.TestCase):
    def test_function_signature_with_types_and_return(self):
        res = H.hover(DOC_SRC, 2, 4)
        self.assertEqual(res["kind"], "function")
        self.assertIn("fn add(a: Int, b: Int) -> Int", res["contents"])

    def test_doc_comment_above_declaration_is_included_in_order(self):
        res = H.hover(DOC_SRC, 2, 4)
        self.assertIn("Adds two numbers. Pure.", res["contents"])

    def test_double_slash_comments_are_docs_too(self):
        src = "// Says hi.\nfn hi():\n    return true\n"
        res = H.hover(src, 1, 4)
        self.assertIn("Says hi.", res["contents"])

    def test_doc_stops_at_non_comment_line(self):
        src = "# unrelated note\nlet z = 1\n# Real doc.\nfn f():\n    return true\n"
        res = H.hover(src, 3, 3)  # the name `f` sits at column index 3
        self.assertIn("Real doc.", res["contents"])
        self.assertNotIn("unrelated", res["contents"])

    def test_no_docs_gives_signature_only(self):
        res = H.hover("fn main():\n    return true\n", 0, 4)
        self.assertIn("fn main()", res["contents"])
        self.assertNotIn("\n\n\n", res["contents"])

    def test_call_site_resolves_to_the_declaration(self):
        line = DOC_SRC.splitlines()[7]
        res = H.hover(DOC_SRC, 7, _col(line, "add"))
        self.assertEqual(res["kind"], "function")
        self.assertIn("fn add(a: Int, b: Int) -> Int", res["contents"])


class TypeAndKeywordTests(unittest.TestCase):
    def test_builtin_type_on_parameter_annotation(self):
        res = H.hover(DOC_SRC, 2, _col("fn add(a: Int", "Int"))
        self.assertEqual(res["kind"], "type")
        self.assertIn("64-bit signed integer", res["contents"])

    def test_keyword_hover(self):
        res = H.hover(DOC_SRC, 3, _col("    return a + b", "return"))
        self.assertEqual(res["kind"], "keyword")
        self.assertIn("Returns a value", res["contents"])

    def test_unknown_identifier_returns_none(self):
        self.assertIsNone(H.hover("fn main():\n    let s = 1 + 2\n", 1, 8))

    def test_whitespace_returns_none(self):
        self.assertIsNone(H.hover("fn main():\n    let s = 1\n", 1, 2))


class TensorShapeTests(unittest.TestCase):
    def test_static_shape_reports_rank_and_element_count(self):
        line = DOC_SRC.splitlines()[6]
        res = H.hover(DOC_SRC, 6, _col(line, "Tensor"))
        self.assertEqual(res["kind"], "tensor-shape")
        self.assertIn("Tensor[2, 3]", res["contents"])
        self.assertIn("Shape (2, 3): rank 2, 6 elements.", res["contents"])

    def test_scalar_tensor_is_rank_zero(self):
        src = "fn main():\n    let s: Tensor[] = 0\n"
        res = H.hover(src, 1, _col("    let s: Tensor[]", "Tensor"))
        self.assertIn("scalar tensor", res["contents"])

    def test_single_element_uses_singular(self):
        src = "fn main():\n    let s: Tensor[1] = 0\n"
        res = H.hover(src, 1, _col("    let s: Tensor[1]", "Tensor"))
        self.assertIn("1 element.", res["contents"])

    def test_symbolic_dimension_is_marked_as_resolved_at_use(self):
        src = "fn f(x: Tensor[N, 4]):\n    return x\n"
        res = H.hover(src, 0, _col("fn f(x: Tensor[N, 4]", "Tensor"))
        self.assertIn("symbolic dimensions", res["contents"])
        self.assertNotIn("elements", res["contents"])

    def test_malformed_tensor_falls_back_to_type_doc(self):
        src = "fn f(x: Tensor[2,,3]):\n    return x\n"
        res = H.hover(src, 0, _col("fn f(x: Tensor[2,,3]", "Tensor"))
        self.assertEqual(res["kind"], "type")

    def test_shape_from_function_signature(self):
        src = "fn scale(t: Tensor[4, 4], k: Float) -> Tensor[4, 4]:\n    return t\n"
        res = H.hover(src, 0, _col(src, "Tensor"))
        self.assertIn("16 elements", res["contents"])


class PositionAndErrorTests(unittest.TestCase):
    def test_line_past_end_is_rejected(self):
        with self.assertRaises(H.HoverError):
            H.hover(DOC_SRC, 999, 0)

    def test_negative_line_or_character_rejected(self):
        with self.assertRaises(H.HoverError):
            H.hover(DOC_SRC, -1, 0)
        with self.assertRaises(H.HoverError):
            H.hover(DOC_SRC, 0, -1)

    def test_document_that_does_not_lex_is_a_hover_error(self):
        with self.assertRaises(H.HoverError):
            H.hover('fn main():\n    let s = "unterminated\n', 1, 4)

    def test_second_function_is_resolved_correctly(self):
        src = "fn a():\n    return true\n\nfn b(x: Float) -> Float:\n    return x\n"
        res = H.hover(src, 3, 3)  # the name `b` sits at column index 3
        self.assertIn("fn b(x: Float) -> Float", res["contents"])


def main() -> int:
    import unittest as ut
    suite = ut.TestSuite()
    for case in (SignatureTests, TypeAndKeywordTests, TensorShapeTests, PositionAndErrorTests):
        suite.addTests(ut.defaultTestLoader.loadTestsFromTestCase(case))
    result = ut.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("LSP_HOVER_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
