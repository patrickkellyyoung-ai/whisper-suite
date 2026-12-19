"""WHISP2-150-R2: v2.0.0 readiness report over the files that are actually on disk."""
from __future__ import annotations

import unittest
from pathlib import Path

TOKEN = "WHISP2-150-R2_OK"
LANG = Path(__file__).resolve().parents[1]
REQUIRED = (
    LANG / "selfhost" / "vm_exec.wh",
    LANG / "selfhost" / "bootstrap_stage2.py",
    LANG / "selfhost" / "monomorph.wh",
    LANG / "ecosystem" / "pkg_registry.py",
    LANG / "ecosystem" / "lsp_complete.py",
)


class SignoffError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def survey(root: Path = LANG) -> dict:
    if not root.is_dir():
        raise SignoffError("missing")
    files = []
    empty = []
    for folder in (root / "selfhost", root / "ecosystem"):
        if not folder.is_dir():
            raise SignoffError("missing")
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".py", ".wh"}:
                continue
            if "__pycache__" in path.parts:
                continue
            size = path.stat().st_size
            files.append(path)
            if size < 40:
                empty.append(path.name)
    missing = [path.name for path in REQUIRED if not path.is_file() or path.stat().st_size < 40]
    total = sum(path.stat().st_size for path in files)
    if not files:
        raise SignoffError("empty")
    return {
        "files": len(files),
        "bytes": total,
        "empty": empty,
        "missing": missing,
        "ready": not empty and not missing,
    }


class SignoffTests(unittest.TestCase):
    def test_tree_is_nonempty_and_names_gaps(self):
        report = survey()
        self.assertGreaterEqual(report["files"], 10)
        self.assertGreater(report["bytes"], 1000)
        self.assertEqual(report["missing"], [])
        self.assertTrue(report["ready"])

    def test_missing_root(self):
        with self.assertRaises(SignoffError) as missing:
            survey(LANG / "no-such-signoff-root")
        self.assertEqual(missing.exception.code, "missing")


def main() -> None:
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(SignoffTests)
    )
    report = survey()
    print(
        f"files={report['files']} bytes={report['bytes']} empty={len(report['empty'])} "
        f"missing={len(report['missing'])} ready={report['ready']}"
    )
    if result.wasSuccessful() and report["ready"]:
        print(TOKEN)
        print("PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
