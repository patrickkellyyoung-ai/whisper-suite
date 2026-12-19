"""ATLAS3-200: v3.0.0 zero-wrapper readiness report.

Scans the native tree for a llama-server spawn and attaches the
20-message coherence ratio. Docstring mentions are counted. They
do not by themselves fail the sign-off. A subprocess call whose
constant arguments name llama does.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

from test_multi_turn import healthy_dialogue, score_transcript

TOKEN = "ATLAS3-200_OK"
NATIVE = Path(__file__).resolve().parents[1]
SPAWN_FUNCS = {"Popen", "call", "run", "check_call", "check_output", "system"}


class SignoffError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _constants(node: ast.AST) -> str:
    parts = []
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            parts.append(child.value.lower())
    return " ".join(parts)


def scan(root: Path = NATIVE) -> dict:
    if not root.is_dir():
        raise SignoffError("missing")
    files = 0
    mentions = 0
    spawns = 0
    for path in sorted(root.rglob("*.py")):
        files += 1
        source = path.read_text(encoding="utf-8")
        low = source.lower()
        if "llama-server" in low or "llama.cpp" in low or "llama_cpp" in low:
            mentions += 1
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise SignoffError("malformed") from exc
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name not in SPAWN_FUNCS:
                continue
            blob = _constants(node)
            if "llama" in blob:
                spawns += 1
    if files < 1:
        raise SignoffError("empty")
    coherence = score_transcript(healthy_dialogue())
    return {
        "files": files,
        "mentions": mentions,
        "spawns": spawns,
        "ratio": coherence["ratio"],
        "ready": spawns == 0 and not coherence["degraded"],
    }


class SignoffTests(unittest.TestCase):
    def test_native_tree_has_no_llama_spawn(self):
        report = scan()
        self.assertGreaterEqual(report["files"], 5)
        self.assertGreaterEqual(report["mentions"], 1)
        self.assertEqual(report["spawns"], 0)
        self.assertFalse(report["ratio"] == 1)
        self.assertTrue(report["ready"])

    def test_missing_root(self):
        with self.assertRaises(SignoffError) as missing:
            scan(NATIVE / "no-such-cutover-root")
        self.assertEqual(missing.exception.code, "missing")


def main() -> None:
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(SignoffTests)
    )
    report = scan()
    print(
        f"files={report['files']} mentions={report['mentions']} "
        f"spawns={report['spawns']} ratio={report['ratio']} ready={report['ready']}"
    )
    if result.wasSuccessful() and report["ready"]:
        print(TOKEN)
        print("PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
