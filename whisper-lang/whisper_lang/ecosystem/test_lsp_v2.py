"""LSP v2 protocol conformance and latency suite (WHISP2-133).

Conformance checks the result shapes the LSP specification requires, on the real
lsp_hover and lsp_nav modules:
  * positions are 0-based (line, character);
  * hover returns null (None) when there is nothing to show, and a MarkedString
    `contents` value otherwise;
  * out-of-range positions are rejected with an error, not answered;
  * a definition result is a Location: uri echoed back, range with start <= end and
    integer line/character;
  * results survive JSON encoding unchanged, and repeated requests are deterministic.

Latency measures real wall-clock time over a 2,000+ line document and asserts that the
95th percentile of each request stays under the budget below.
"""
import json
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lsp_hover as H  # noqa: E402
import lsp_nav as N  # noqa: E402

LATENCY_BUDGET_MS = 250.0
LATENCY_SAMPLES = 30

DOC = (
    "# Adds one.\n"
    "fn add(a: Int) -> Int:\n"
    "    return a + 1\n"
    "\n"
    "fn main():\n"
    "    let w: Tensor[2, 3] = w0\n"
    "    let x = add(1)\n"
)


def _big_document(functions: int = 700) -> str:
    parts = []
    for i in range(functions):
        parts.append(f"fn f{i}(x: Tensor[{i % 5 + 1}, 4]) -> Int:\n    return {i}\n\n")
    return "".join(parts)


def _col(line: str, needle: str) -> int:
    return line.index(needle)


def _p95(samples_ms: list[float]) -> float:
    ordered = sorted(samples_ms)
    idx = max(0, int(round(0.95 * len(ordered))) - 1)
    return ordered[idx]


class HoverConformanceTests(unittest.TestCase):
    def test_zero_based_position_resolves_the_name(self):
        res = H.hover(DOC, 1, 3)  # `add` starts at character 3
        self.assertIsNotNone(res)
        self.assertIn("fn add(a: Int) -> Int", res["contents"])

    def test_one_character_before_the_name_is_not_the_name(self):
        self.assertIsNone(H.hover(DOC, 1, 2))  # the space before `add`

    def test_nothing_to_show_returns_null(self):
        self.assertIsNone(H.hover("fn main():\n    let s = 1\n", 1, 2))

    def test_contents_is_a_marked_string(self):
        res = H.hover(DOC, 1, 3)
        self.assertIsInstance(res["contents"], str)
        self.assertTrue(res["contents"].strip())

    def test_out_of_range_position_is_rejected_not_answered(self):
        with self.assertRaises(H.HoverError):
            H.hover(DOC, 10_000, 0)
        with self.assertRaises(H.HoverError):
            H.hover(DOC, 0, -5)

    def test_hover_result_survives_json_round_trip(self):
        res = H.hover(DOC, 1, 3)
        self.assertEqual(json.loads(json.dumps(res)), res)

    def test_repeated_requests_are_deterministic(self):
        first = [H.hover(DOC, 6, 12) for _ in range(5)]
        self.assertTrue(all(r == first[0] for r in first))


class DefinitionConformanceTests(unittest.TestCase):
    def test_definition_is_a_location_with_uri_and_range(self):
        loc = N.goto_definition(DOC, 6, 12, uri="file:///conf.wh")
        self.assertEqual(loc["uri"], "file:///conf.wh")
        self.assertEqual(set(loc["range"]), {"start", "end"})

    def test_range_is_ordered_and_integer_valued(self):
        loc = N.goto_definition(DOC, 6, 12)
        start, end = loc["range"]["start"], loc["range"]["end"]
        for pos in (start, end):
            self.assertIsInstance(pos["line"], int)
            self.assertIsInstance(pos["character"], int)
        self.assertLessEqual((start["line"], start["character"]), (end["line"], end["character"]))

    def test_definition_points_at_the_declaration_line(self):
        loc = N.goto_definition(DOC, 6, 12)
        self.assertEqual(loc["range"]["start"]["line"], 1)  # `fn add` is on line 1

    def test_unknown_symbol_has_no_definition(self):
        src = "fn main():\n    let s = missing_name\n"
        self.assertIsNone(N.goto_definition(src, 1, _col(src.splitlines()[1], "missing_name")))

    def test_let_binding_is_its_own_definition(self):
        # `s` in `let s = 1` is the declaration itself, so it resolves to a location.
        loc = N.goto_definition("fn main():\n    let s = 1\n", 1, 8)
        self.assertIsNotNone(loc)
        self.assertEqual(loc["range"]["start"]["line"], 1)

    def test_definition_result_survives_json_round_trip(self):
        loc = N.goto_definition(DOC, 6, 12)
        self.assertEqual(json.loads(json.dumps(loc)), loc)


class LatencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = _big_document()
        cls.lines = cls.doc.count("\n")

    def test_document_is_large_enough_to_matter(self):
        self.assertGreaterEqual(self.lines, 2000)

    def test_hover_p95_is_under_budget(self):
        samples = []
        # line 1050 is `fn f350(...)`: the name starts at character 3
        for _ in range(LATENCY_SAMPLES):
            t0 = time.perf_counter()
            res = H.hover(self.doc, 1050, 3)
            samples.append((time.perf_counter() - t0) * 1000)
            self.assertIsNotNone(res)
        p95 = _p95(samples)
        print(f"\n[latency] hover p95={p95:.2f}ms over {self.lines} lines (budget {LATENCY_BUDGET_MS}ms)")
        self.assertLess(p95, LATENCY_BUDGET_MS)

    def test_definition_p95_is_under_budget(self):
        samples = []
        for _ in range(LATENCY_SAMPLES):
            t0 = time.perf_counter()
            loc = N.goto_definition(self.doc, 0, 3)
            samples.append((time.perf_counter() - t0) * 1000)
            self.assertIsNotNone(loc)
        p95 = _p95(samples)
        print(f"[latency] definition p95={p95:.2f}ms over {self.lines} lines (budget {LATENCY_BUDGET_MS}ms)")
        self.assertLess(p95, LATENCY_BUDGET_MS)


def main() -> int:
    import unittest as ut
    suite = ut.TestSuite()
    for case in (HoverConformanceTests, DefinitionConformanceTests, LatencyTests):
        suite.addTests(ut.defaultTestLoader.loadTestsFromTestCase(case))
    result = ut.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("LSP_V2_CONFORMANCE_OK: protocol shapes and latency budget verified")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
