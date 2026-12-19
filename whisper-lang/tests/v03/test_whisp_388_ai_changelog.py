"""WHISP-388: commit parsing, categorized fallback, AI and CLI output tests."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools import ai_changelog as changelog
from whisper_lang.cli.main import main as whisper_main

PASS_TOKEN = "WHISP-388 PASS"


@pytest.fixture
def output_path():
    path = Path(__file__).parent / f".whisp-388-{uuid.uuid4().hex}.md"
    yield path
    path.unlink(missing_ok=True)


def test_git_log_parser_and_fallback_categories() -> None:
    raw = (
        "a" * 40 + "\x1f2026-12-01T12:00:00-06:00\x1ffeat(cli): add changelog\x1fUseful summary\x1e\n"
        + "b" * 40 + "\x1f2026-12-02T12:00:00-06:00\x1ffix: handle empty history\x1f\x1e\n"
        + "c" * 40 + "\x1f2026-12-03T12:00:00-06:00\x1fdocs: explain options\x1f\x1e\n"
    )
    commits = changelog.parse_git_log(raw)
    assert len(commits) == 3 and commits[0].body == "Useful summary"
    markdown = changelog.fallback_changelog(commits, version="v1.2")
    assert "## [v1.2]" in markdown
    assert "### Added" in markdown and "add changelog (aaaaaaa)" in markdown
    assert "### Fixed" in markdown and "handle empty history (bbbbbbb)" in markdown
    assert "### Documentation" in markdown and "explain options (ccccccc)" in markdown
    assert "No commits found" in changelog.fallback_changelog([], version="v1.2")


def test_ai_success_failure_and_prompt_provenance() -> None:
    commits = [changelog.Commit("d" * 40, "2026-12-01", "feat: add widget")]
    result = changelog.generate_changelog(commits, version="v2", ai_fn=lambda prompt: "## v2\n\n- Better widget")
    assert result.source == "ai" and "Better widget" in result.markdown
    assert "ddddddd feat: add widget" in changelog.build_prompt(commits, version="v2")

    def failing(_prompt: str) -> str:
        raise ConnectionError("studio offline")

    fallback = changelog.generate_changelog(commits, version="v2", ai_fn=failing)
    assert fallback.source == "offline" and "studio offline" in (fallback.warning or "")
    assert "Added" in fallback.markdown and "widget" in fallback.markdown
    empty = changelog.generate_changelog([], ai_fn=lambda _prompt: pytest.fail("empty input must not call AI"))
    assert empty.source == "offline" and "No commits found" in empty.markdown


def test_git_errors_and_cli_file_output(monkeypatch: pytest.MonkeyPatch, output_path: Path,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(changelog.ChangelogError, match="could not read Git history"):
        changelog.collect_commits(output_path.parent / "not-a-repo", limit=1)
    with pytest.raises(changelog.ChangelogError, match="limit"):
        changelog.collect_commits(".", limit=0)
    assert whisper_main(["changelog", "--repo", str(output_path.parent / "not-a-repo")]) == 1
    assert "could not read Git history" in capsys.readouterr().err

    commits = [changelog.Commit("e" * 40, "2026-12-01", "fix: retain output")]
    monkeypatch.setattr(changelog, "collect_commits", lambda *args, **kwargs: commits)
    assert changelog.main(["--repo", ".", "--version", "v3", "--output", str(output_path)]) == 0
    written = output_path.read_text(encoding="utf-8")
    assert "## [v3]" in written and "retain output (eeeeeee)" in written


def main() -> None:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result != 0:
        raise SystemExit(int(result))
    print(PASS_TOKEN)


if __name__ == "__main__":
    main()
