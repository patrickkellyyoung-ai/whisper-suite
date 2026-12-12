# APEX-055: grounded repository architecture summary tests.
#
# Acceptance: every cited file/symbol in the generated summary exists
# on disk at the cited line. The summary is deterministic, derives its
# facts from the real scan/index/graph, and its verifier rejects
# invented citations instead of trusting them.
#
# Run: python tests/test_apex_055_repo_summary.py
from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.repo_summary import (  # noqa: E402
    ArchitectureSummary,
    Citation,
    summarize_repository,
)


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def synthetic_repo(root: Path) -> None:
    write(root, "pyproject.toml",
          '[project]\nname = "grounded-demo"\ndependencies = ["httpx", "numpy"]\n')
    write(root, "app/__init__.py", '"""Demo package."""\n')
    write(root, "app/core.py",
          '"""Core."""\n'
          "\n"
          "\n"
          "class Engine:\n"
          "    def run(self):\n"
          "        return 1\n"
          "\n"
          "\n"
          "def build_engine():\n"
          "    return Engine()\n")
    write(root, "app/cli.py",
          "from app.core import build_engine\n"
          "\n"
          "\n"
          "def main():\n"
          "    engine = build_engine()\n"
          "    return engine.run()\n"
          "\n"
          "\n"
          "if __name__ == \"__main__\":\n"
          "    raise SystemExit(main())\n")
    write(root, "app/ignored.py", "raise RuntimeError('should be gitignored')\n")
    write(root, ".gitignore", "app/ignored.py\n")
    write(root, "README.md", "# Grounded demo\n")


def cited_paths(summary: ArchitectureSummary) -> list[str]:
    return [c.path for c in summary.citations]


def assert_citations_real(summary: ArchitectureSummary, root: Path) -> int:
    """Independent check (not via verify()): re-read every citation."""
    checked = 0
    for cite in summary.citations:
        target = root / cite.path
        assert target.is_file(), f"cited file missing on disk: {cite.path}"
        if cite.line is not None:
            lines = target.read_text(encoding="utf-8").splitlines()
            assert 1 <= cite.line <= len(lines), f"{cite.render()} out of range"
            assert cite.symbol in lines[cite.line - 1], (
                f"{cite.render()}: symbol not on line: {lines[cite.line - 1]!r}")
        checked += 1
    return checked


# --------------------------------------------------------------------------
def test_synthetic_summary_is_grounded():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        synthetic_repo(root)
        summary = summarize_repository(root)

        assert summary.project_name == "grounded-demo", summary.project_name
        assert summary.languages["Python"]["files"] == 3
        # gitignored file excluded from the summary entirely.
        assert not any("ignored.py" in p for p in cited_paths(summary))
        assert not any("ignored.py" in pkg["path"] for pkg in summary.packages)

        pkg = next(p for p in summary.packages if p["path"] == "app")
        assert pkg["modules"] == 3
        names = {s["name"] for s in pkg["symbols"]}
        assert "Engine" in names or "build_engine" in names, names

        entries = [c.render() for c in summary.entrypoints]
        assert "app/cli.py:4 main" in entries, entries

        # Every cited file/symbol really exists at the cited line.
        checked = assert_citations_real(summary, root)
        assert checked >= 4, checked
        report = summary.verify(root)
        assert report["ok"], report["problems"]
        assert report["checked"] == checked

        md = summary.to_markdown()
        assert "grounded-demo" in md
        assert "app/cli.py:4 main" in md
        assert "app/core.py:" in md
        assert "app/cli.py -> app/core.py" in md.replace("`", "")
        # No absolute/temp paths and no timestamps leak into the report.
        assert td not in md
        assert str(root) not in md


def test_summary_is_deterministic():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        synthetic_repo(root)
        first = summarize_repository(root)
        second = summarize_repository(root)
        assert first.to_markdown() == second.to_markdown()
        assert first.to_dict() == second.to_dict()
        digest = lambda s: hashlib.sha256(s.to_markdown().encode()).hexdigest()  # noqa: E731
        assert digest(first) == digest(second)


def test_verifier_rejects_invented_citations():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        synthetic_repo(root)
        summary = summarize_repository(root)
        assert summary.verify(root)["ok"]

        # 1. A file that does not exist.
        bad = summarize_repository(root)
        bad.citations = [*bad.citations, Citation("app/ghost.py", kind="file")]
        report = bad.verify(root)
        assert not report["ok"]
        assert any("does not exist" in p for p in report["problems"]), report

        # 2. A real file with an invented line number past EOF.
        bad2 = summarize_repository(root)
        bad2.citations = [*bad2.citations,
                          Citation("app/core.py", 10_000, "nope", "symbol")]
        report2 = bad2.verify(root)
        assert not report2["ok"]
        assert any("only" in p and "lines" in p for p in report2["problems"]), report2

        # 3. A real line that does not contain the claimed symbol.
        bad3 = summarize_repository(root)
        core_lines = (root / "app/core.py").read_text().splitlines()
        ws_line = next(i for i, ln in enumerate(core_lines, 1) if not ln.strip())
        bad3.citations = [*bad3.citations,
                          Citation("app/core.py", ws_line, "Hallucinated", "symbol")]
        report3 = bad3.verify(root)
        assert not report3["ok"]
        assert any("symbol not found" in p for p in report3["problems"]), report3

        # 4. Path traversal is refused even if the file exists outside root.
        outside = root.parent / "outside_secret.py"
        outside.write_text("SECRET = 1\n", encoding="utf-8")
        try:
            bad4 = summarize_repository(root)
            bad4.citations = [*bad4.citations,
                              Citation("../outside_secret.py", 1, "SECRET", "symbol")]
            report4 = bad4.verify(root)
            assert not report4["ok"]
            assert any("escapes repository root" in p for p in report4["problems"]), report4
        finally:
            outside.unlink(missing_ok=True)


def test_real_repo_summary_grounded_and_factual():
    summary = summarize_repository(ROOT)
    paths = {c.path for c in summary.citations}

    # Facts the report claims about this repository, checked independently.
    assert "apex/coding/repo_summary.py" in {
        p for p in (ROOT / "apex/coding").glob("*.py")
    } or (ROOT / "apex/coding/repo_summary.py").is_file()
    assert (ROOT / "apex/contracts.py").is_file()
    assert summary.languages["Python"]["files"] >= 10

    # Nothing is cited that is not a real file inside this repository.
    for cite in summary.citations:
        assert not cite.path.startswith("/"), cite.path
        assert ".." not in cite.path.split("/"), cite.path
        assert (ROOT / cite.path).is_file(), cite.path

    checked = assert_citations_real(summary, ROOT)
    assert checked >= 10, checked
    report = summary.verify(ROOT)
    assert report["ok"], report["problems"][:5]

    md = summary.to_markdown()
    # The report must describe this repository's own architecture truthfully.
    assert "apex/coding/repo_summary.py:" in md
    assert "apex/contracts.py" in md
    assert str(ROOT) not in md and str(Path.home()) not in md
    assert "APEX" in md or "apex" in md

    payload = summary.to_dict()
    assert payload["file_count"] == summary.file_count
    assert payload["total_bytes"] == summary.total_bytes > 0
    assert payload["citations"] == [c.to_dict() for c in summary.citations]


def test_error_on_bad_root():
    missing = Path(tempfile.gettempdir()) / "definitely_missing_apex_055_root"
    shutil.rmtree(missing, ignore_errors=True)
    try:
        summarize_repository(missing)
    except ValueError as exc:
        assert "not a directory" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected SummaryError for missing root")


def main() -> int:
    tests = [
        test_synthetic_summary_is_grounded,
        test_summary_is_deterministic,
        test_verifier_rejects_invented_citations,
        test_real_repo_summary_grounded_and_factual,
        test_error_on_bad_root,
    ]
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")
    print(f"APEX-055 PASS: {len(tests)} tests - every cited file/symbol "
          "verified on disk; invented citations rejected")
    print("APEX055_REPO_SUMMARY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
