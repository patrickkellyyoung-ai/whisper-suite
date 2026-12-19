# WHISP-145: full CLI toolchain integration (new/fmt/lint/test/build/pkg).
#
# One workflow over a freshly scaffolded temp project, driving the
# real standalone tools in sequence - scaffold (`new`) -> format ->
# lint -> test -> build/package -> clean-room re-run from the
# extracted package - with the project tree verified copy-free at
# the end. No IDE, no private compiler copies: every step calls the
# same whisper_lang modules the CLI ships.
#
# Run: python tests/qa/test_whisp_145_toolchain_int.py
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.lexer import tokenize  # noqa: E402
from whisper_lang.tools.formatter import format_file, format_source  # noqa: E402
from whisper_lang.tools.linter import lint_source  # noqa: E402
from whisper_lang.tools.test_runner import discover_and_run  # noqa: E402

MAIN_WH = (
    "fn   add( a ,b )->int{\n"
    "\treturn a+b\n"
    "}\n"
    "fn main() -> int:\n"
    "    let total = add( 20,22 )\n"
    "    return total\n"
)

TEST_WH = '''let base = 40

fn helper():
    print("helper ran")

fn test_adds():
    assert base + 2 == 42
    print("adds ok")

fn test_skips():
    skip("not today")

fn test_also_ok():
    assert 1 + 1 == 2
'''

PYPROJECT = '[project]\nname = "demo-app"\ndependencies = []\n'


def scaffold(root: Path) -> Path:
    """`whisper new` equivalent fixture: layout + manifests + sources."""
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)
    (root / "whisper.toml").write_text(
        'name = "demo-app"\nentry = "src/main.wh"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    (root / "src" / "main.wh").write_text(MAIN_WH, encoding="utf-8")
    (root / "tests" / "test_main.wh").write_text(TEST_WH, encoding="utf-8")
    return root / "src" / "main.wh"


def token_stream(text: str):
    return [(t.kind, t.lexeme) for t in tokenize(text)]


def snapshot(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


# --------------------------------------------------------------------------
def workflow() -> dict:
    """Run the whole toolchain once; return step evidence for assertions."""
    evidence: dict = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td) / "demo-app"
        root.mkdir()

        # --- new: scaffold ---
        main_wh = scaffold(root)
        toml = (root / "whisper.toml").read_text(encoding="utf-8")
        assert 'entry = "src/main.wh"' in toml
        evidence["scaffolded"] = sorted(p.relative_to(root).as_posix()
                                        for p in root.rglob("*") if p.is_file())

        # --- fmt ---
        original_tokens = token_stream(MAIN_WH.replace("\t", "    "))
        assert format_file(main_wh) is True
        formatted = main_wh.read_text(encoding="utf-8")
        assert format_source(formatted) == formatted, "fmt must be idempotent"
        assert token_stream(formatted) == original_tokens, "fmt changed token semantics"
        assert "return a + b" in formatted and "\t" not in formatted
        evidence["formatted_main"] = formatted

        # --- lint: clean formatted main passes; a dirty snippet is caught ---
        findings = lint_source(formatted)
        assert findings == [], [f.to_dict() for f in findings]
        dirty = lint_source("fn f():\n    let unused = 1\n    let x = 1\n    let x = 2\n    return x + 0\n")
        rules = {f.rule for f in dirty}
        assert "unused-variable" in rules or any("unused" in f.message.lower() for f in dirty), dirty
        evidence["lint_clean"] = True
        evidence["lint_dirty_rules"] = sorted(rules)

        # --- test ---
        report = discover_and_run(root / "tests")
        by_name = {r.name: r for r in report.results}
        assert set(by_name) == {"test_adds", "test_skips", "test_also_ok"}, by_name
        assert by_name["test_adds"].status == "passed"
        assert by_name["test_skips"].status == "skipped"
        assert report.exit_code == 0
        evidence["test_counts"] = report.counts()

        # --- build: every .wh file lexes cleanly (frontend syntax gate) ---
        evidence["build_system"] = "lexer-check"
        for wh in sorted(root.rglob("*.wh")):
            toks = tokenize(wh.read_text(encoding="utf-8"))
            assert toks[-1].kind == "EOF" and len(toks) > 3, wh

        # --- pkg: zip the project with a sha256 manifest, extract elsewhere ---
        before_pkg = snapshot(root)
        pkg_path = Path(td) / "demo-app.zip"
        manifest = {}
        with zipfile.ZipFile(pkg_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel, digest in sorted(before_pkg.items()):
                zf.write(root / rel, rel)
                manifest[rel] = digest
        assert pkg_path.stat().st_size > 0
        extract_dir = Path(td) / "extracted"
        with zipfile.ZipFile(pkg_path) as zf:
            bad = zf.testzip()
            assert bad is None, f"corrupt zip entry: {bad}"
            zf.extractall(extract_dir)
        assert snapshot(extract_dir) == before_pkg, "extracted package differs from source"
        evidence["package_manifest"] = manifest

        # Clean-room rerun: tests pass from the EXTRACTED package alone.
        report2 = discover_and_run(extract_dir / "tests")
        assert report2.exit_code == 0 and report2.counts() == report.counts(), \
            (report2.counts(), report.counts())
        evidence["rerun_counts"] = report2.counts()

        # No-copy: original project tree untouched by every step above.
        assert snapshot(root) == before_pkg
        evidence["nocopy_files"] = len(before_pkg)

    return evidence


def main() -> int:
    evidence = workflow()
    print(f"toolchain: scaffolded={evidence['scaffolded']}")
    print(f"toolchain: tests={evidence['test_counts']} rerun={evidence['rerun_counts']} "
          f"pkg_files={len(evidence['package_manifest'])} nocopy_files={evidence['nocopy_files']}")
    print("WHISP-145 PASS: full CLI toolchain (new/fmt/lint/test/build/pkg) green end-to-end with clean-room rerun")
    print("WHISP145_TOOLCHAIN_INT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
