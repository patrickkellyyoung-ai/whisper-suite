"""Tests for whisper_lang/swarm_sdk/wh_web_runner.py (WHISP2-105-R2).

Compiles .wh exports to WebAssembly binaries and runs them under Node.js. Covers
the LEB128 encoders, module structure, a seeded randomized comparison against the
Python reference (with the division and overflow edge cases included), the guards
that stop WebAssembly from trapping on division by zero or MIN / -1, the generated
browser page (embedded module bytes, form spec, no external resources), and error
reporting for bad input and a missing Node.js.

Run:  python -I tests\\test_whisp2_105_wh_web_runner.py   (prints WHISP2-105-R2 PASS)
"""
from __future__ import annotations

import base64
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "whisper_lang" / "swarm_sdk"
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

import wh_c_abi as abi  # noqa: E402
import wh_web_runner as wr  # noqa: E402

ARITH = """\
@export
fn add(a: i64, b: i64) -> i64:
    return a + b * 2

@export
fn quotient(a: i64, b: i64) -> i64:
    return a / b

@export
fn remainder(a: i64, b: i64) -> i64:
    return a % b

@export
fn mixed(a: i64, b: i64) -> i64:
    return (a - b) * -3 + a % b
"""


def reference(exports, name, args):
    exp = next(e for e in exports if e.name == name)
    return abi.evaluate(exp.tree, dict(zip(exp.params, args)))


class EncodingTests(unittest.TestCase):
    def test_unsigned_leb128(self):
        self.assertEqual(wr._uleb(0), b"\x00")
        self.assertEqual(wr._uleb(127), b"\x7f")
        self.assertEqual(wr._uleb(128), b"\x80\x01")
        self.assertEqual(wr._uleb(624485), b"\xe5\x8e\x26")

    def test_signed_leb128(self):
        self.assertEqual(wr._sleb(0), b"\x00")
        self.assertEqual(wr._sleb(-1), b"\x7f")
        self.assertEqual(wr._sleb(63), b"\x3f")
        self.assertEqual(wr._sleb(64), b"\xc0\x00")
        self.assertEqual(wr._sleb(-64), b"\x40")
        self.assertEqual(wr._sleb(-65), b"\xbf\x7f")

    def test_unsigned_rejects_negative(self):
        with self.assertRaises(wr.WasmError):
            wr._uleb(-1)


class ModuleStructureTests(unittest.TestCase):
    def test_magic_version_and_sections(self):
        module = wr.compile_module(abi.parse_exports(ARITH))
        self.assertEqual(module[:8], b"\x00asm\x01\x00\x00\x00")
        # Section ids appear in order: type 1, function 3, export 7, code 10.
        ids = []
        pos = 8
        while pos < len(module):
            ids.append(module[pos])
            size, pos = _read_uleb(module, pos + 1)
            pos += size
        self.assertEqual(ids, [1, 3, 7, 10])

    def test_export_names_are_present(self):
        module = wr.compile_module(abi.parse_exports(ARITH))
        for name in (b"add", b"quotient", b"remainder", b"mixed"):
            self.assertIn(name, module)

    def test_empty_export_list_rejected(self):
        with self.assertRaises(wr.WasmError):
            wr.compile_module([])


def _read_uleb(data, pos):
    result = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return result, pos


class NativeAgreementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exports = abi.parse_exports(ARITH)
        cls.module = wr.compile_module(cls.exports)

    def run_batch(self, calls):
        got = wr.node_run(self.module, calls)
        want = [str(reference(self.exports, name, args)) for name, args in calls]
        return got, want

    def test_guarded_edge_cases(self):
        calls = [
            ("add", [abi.I64_MAX, 1]),
            ("quotient", [-7, 2]), ("quotient", [7, -2]),
            ("remainder", [-7, 2]), ("remainder", [7, -2]),
            ("quotient", [9, 0]), ("remainder", [9, 0]),
            ("quotient", [abi.I64_MIN, -1]), ("remainder", [abi.I64_MIN, -1]),
            ("mixed", [abi.I64_MIN, -1]),
        ]
        got, want = self.run_batch(calls)
        self.assertEqual(got, want)

    def test_randomised_agreement(self):
        rng = random.Random(105)
        calls = []
        for _ in range(250):
            a = rng.randint(-10 ** 9, 10 ** 9)
            b = rng.randint(-10 ** 4, 10 ** 4)
            for name in ("add", "quotient", "remainder", "mixed"):
                calls.append((name, [a, b]))
        got, want = self.run_batch(calls)
        self.assertEqual(got, want)

    def test_full_range_operands_agree(self):
        rng = random.Random(7)
        calls = []
        for _ in range(120):
            a = rng.randint(abi.I64_MIN, abi.I64_MAX)
            b = rng.choice([rng.randint(abi.I64_MIN, abi.I64_MAX), -1, 0, 1, 2])
            calls.append(("quotient", [a, b]))
            calls.append(("remainder", [a, b]))
        got, want = self.run_batch(calls)
        self.assertEqual(got, want)


class BrowserPageTests(unittest.TestCase):
    def test_page_embeds_the_exact_module_bytes(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            page = wr.write_html(ARITH, Path(tmp) / "runner.html").read_text(encoding="utf-8")
        match = re.search(r'const WASM_B64 = "([A-Za-z0-9+/=]+)"', page)
        self.assertIsNotNone(match)
        embedded = base64.b64decode(match.group(1))
        self.assertEqual(embedded, wr.compile_module(abi.parse_exports(ARITH)))

    def test_page_lists_each_export_with_its_parameters(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            page = wr.write_html(ARITH, Path(tmp) / "runner.html").read_text(encoding="utf-8")
        self.assertIn('{"name": "add", "params": ["a", "b"]}', page)
        self.assertIn('{"name": "mixed", "params": ["a", "b"]}', page)

    def test_page_loads_nothing_external(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            page = wr.write_html(ARITH, Path(tmp) / "runner.html").read_text(encoding="utf-8")
        self.assertNotRegex(page, r'src="https?:')
        self.assertNotRegex(page, r'href="https?:')
        self.assertIn("WebAssembly.instantiate", page)


class ErrorTests(unittest.TestCase):
    def test_invalid_source_is_reported_by_the_export_parser(self):
        with self.assertRaises(abi.ExportError):
            wr.write_html("fn f() -> i64:\n    return 1\n", Path(tempfile.gettempdir()) / "unused.html")

    def test_missing_node_is_a_clean_error(self):
        module = wr.compile_module(abi.parse_exports(ARITH))
        with self.assertRaises(wr.WasmError):
            wr.node_run(module, [("add", [1, 2])], node=r"C:\no\such\node.exe")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-105-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
