"""WHISP2-149-R2: smoke LSP completion, the package registry, the compiler, and sign-off."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANG = HERE.parent
sys.path.insert(0, str(LANG))
sys.path.insert(0, str(LANG / "selfhost"))

from ecosystem.lsp_complete import complete  # noqa: E402
from ecosystem.pkg_registry import RegistryStore  # noqa: E402
from ecosystem.v2_signoff import survey  # noqa: E402
from bootstrap_stage2 import compile_program  # noqa: E402

TOKEN = "WHISP2-149-R2_OK"


class SmokeError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def run_smoke() -> dict:
    items = complete("fn greet(name: String) -> String:\n    return name\n", 1, 4)
    if not items:
        raise SmokeError("empty")
    with tempfile.TemporaryDirectory(prefix="whisp-reg-") as tmp:
        pkg = Path(tmp) / "northwind"
        pkg.mkdir()
        (pkg / "lib.wh").write_text("let n = 17\nprint(n)\n", encoding="utf-8")
        store = RegistryStore(Path(tmp) / "registry")
        manifest = store.publish_from_dir(pkg, name="northwind", version="0.2.0", description="valley kit")
        found = store.search("valley")
    if len(found) != 1 or found[0].sha256 != manifest.sha256:
        raise SmokeError("missing")
    folded = compile_program("let n = 17\nprint(n)\n")
    if "emit n 17" not in folded:
        raise SmokeError("malformed")
    report = survey()
    if not report["ready"]:
        raise SmokeError("missing")
    return {
        "completions": len(items),
        "sha256": manifest.sha256,
        "files": report["files"],
        "bytes": report["bytes"],
    }


class SmokeTests(unittest.TestCase):
    def test_four_surfaces(self):
        report = run_smoke()
        self.assertGreaterEqual(report["completions"], 1)
        self.assertEqual(len(report["sha256"]), 64)
        self.assertGreaterEqual(report["files"], 10)
        self.assertGreater(report["bytes"], 1000)


def main() -> None:
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(SmokeTests)
    )
    report = run_smoke()
    print(
        f"completions={report['completions']} sha256={report['sha256'][:12]} "
        f"files={report['files']} bytes={report['bytes']}"
    )
    if result.wasSuccessful():
        print(TOKEN)
        print("PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
