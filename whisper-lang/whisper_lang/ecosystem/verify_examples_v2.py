"""WHISP2-148-R2: run the 15 tour lessons and transpile 15 example programs."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ecosystem.tour_lessons import run_all  # noqa: E402
from whisper_lang.vm.full_runtime import _transpile_whisper_to_python  # noqa: E402

TOKEN = "WHISP2-148-R2_OK"
EXAMPLES = ROOT / "examples"


class VerifyError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def example_paths(limit: int = 15) -> list[Path]:
    if limit < 1:
        raise VerifyError("malformed")
    files = sorted(EXAMPLES.glob("*.wh"), key=lambda path: (path.stat().st_size, path.name))
    if len(files) < limit:
        raise VerifyError("missing")
    return files[:limit]


def verify() -> dict:
    lessons = run_all()
    compiled = []
    for path in example_paths(15):
        source = path.read_text(encoding="utf-8")
        python = _transpile_whisper_to_python(source, path.parent)
        if not python.strip():
            raise VerifyError("empty")
        compiled.append((path.name, len(python)))
    emitted = sum(size for _, size in compiled)
    return {
        "lessons": lessons["total"],
        "lesson_passed": lessons["passed"],
        "lesson_failed": lessons["failed"],
        "examples": len(compiled),
        "emitted_chars": emitted,
        "smallest": compiled[0][0],
        "largest": compiled[-1][0],
        "ok": lessons["all_passed"] and len(compiled) == 15 and lessons["failed"] == 0,
    }


class VerifyTests(unittest.TestCase):
    def test_fifteen_lessons_and_fifteen_examples(self):
        report = verify()
        self.assertEqual(report["lessons"], 15)
        self.assertEqual(report["lesson_passed"], 15)
        self.assertEqual(report["lesson_failed"], 0)
        self.assertEqual(report["examples"], 15)
        self.assertGreater(report["emitted_chars"], 1000)
        self.assertTrue(report["ok"])

    def test_bad_limit(self):
        with self.assertRaises(VerifyError) as bad:
            example_paths(0)
        self.assertEqual(bad.exception.code, "malformed")


def main() -> None:
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(VerifyTests)
    )
    report = verify()
    print(
        f"lessons={report['lesson_passed']}/{report['lessons']} examples={report['examples']} "
        f"emitted_chars={report['emitted_chars']} largest={report['largest']} ok={report['ok']}"
    )
    if result.wasSuccessful() and report["ok"]:
        print(TOKEN)
        print("PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
