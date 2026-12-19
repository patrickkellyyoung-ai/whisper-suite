"""WHISP-332 acceptance tests: .gitignore-aware file matcher.

Acceptance: "skips ignored dirs and includes tracked files."
"""

from whisper_lang.stdlib.gitignore_lib import (
    GitignoreMatcher,
    load_matcher,
    parse_pattern,
)


def _matcher(tmp_path, lines):
    (tmp_path / ".gitignore").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_matcher(tmp_path)


def test_walk_skips_ignored_dirs_and_includes_tracked(tmp_path):
    (tmp_path / "keep.py").write_text("x=1\n", encoding="utf-8")
    (tmp_path / "debug.log").write_text("noisy\n", encoding="utf-8")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "out.bin").write_text("built\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("y=2\n", encoding="utf-8")
    matcher = _matcher(tmp_path, ["*.log", "build/"])
    walked = matcher.walk_files(tmp_path)
    assert "keep.py" in walked
    assert "src/main.py" in walked
    assert "debug.log" not in walked
    assert not any(p.startswith("build/") for p in walked)


def test_negation_reincludes_but_last_match_wins(tmp_path):
    (tmp_path / "important.log").write_text("keep\n", encoding="utf-8")
    (tmp_path / "other.log").write_text("drop\n", encoding="utf-8")
    matcher = _matcher(tmp_path, ["*.log", "!important.log"])
    assert not matcher.is_ignored(tmp_path / "important.log", tmp_path)
    assert matcher.is_ignored(tmp_path / "other.log", tmp_path)
    # Reversed order: negation comes first, *.log wins last.
    reversed_matcher = GitignoreMatcher.from_lines(["!important.log", "*.log"])
    assert reversed_matcher.is_ignored(tmp_path / "important.log", tmp_path)


def test_anchored_vs_any_depth(tmp_path):
    (tmp_path / "root.txt").write_text("x\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "root.txt").write_text("y\n", encoding="utf-8")
    anchored = _matcher(tmp_path, ["/root.txt"])
    assert anchored.is_ignored(tmp_path / "root.txt", tmp_path)
    assert not anchored.is_ignored(tmp_path / "sub" / "root.txt", tmp_path)
    floating = GitignoreMatcher.from_lines(["root.txt"])
    assert floating.is_ignored(tmp_path / "sub" / "root.txt", tmp_path)


def test_directory_only_patterns(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("a\n", encoding="utf-8")
    (tmp_path / "docs.md").write_text("file\n", encoding="utf-8")
    matcher = _matcher(tmp_path, ["docs/"])
    assert matcher.is_ignored(tmp_path / "docs", tmp_path, is_dir=True)
    assert matcher.is_ignored(tmp_path / "docs" / "a.md", tmp_path)
    assert not matcher.is_ignored(tmp_path / "docs.md", tmp_path)


def test_glob_semantics_star_question_class(tmp_path):
    matcher = GitignoreMatcher.from_lines(["*.py", "src/file?.txt", "[abc].log"])
    (tmp_path / "src").mkdir()
    assert matcher.is_ignored(tmp_path / "anything.py", tmp_path)
    assert not matcher.is_ignored(tmp_path / "anything.pyx", tmp_path)
    assert matcher.is_ignored(tmp_path / "src" / "file1.txt", tmp_path)
    assert not matcher.is_ignored(tmp_path / "src" / "file12.txt", tmp_path)
    assert matcher.is_ignored(tmp_path / "a.log", tmp_path)
    assert not matcher.is_ignored(tmp_path / "d.log", tmp_path)


def test_double_star_crosses_directories(tmp_path):
    matcher = GitignoreMatcher.from_lines(["**/temp*", "docs/**", "a/**/b.txt"])
    assert matcher.is_ignored(tmp_path / "x" / "y" / "temp1", tmp_path)
    assert matcher.is_ignored(tmp_path / "temp1", tmp_path)
    assert matcher.is_ignored(tmp_path / "docs" / "deep" / "page.md", tmp_path)
    assert matcher.is_ignored(tmp_path / "a" / "b.txt", tmp_path)
    assert matcher.is_ignored(tmp_path / "a" / "x" / "y" / "b.txt", tmp_path)
    assert not matcher.is_ignored(tmp_path / "a" / "x" / "b.md", tmp_path)


def test_comments_blanks_and_escaped_hash(tmp_path):
    matcher = GitignoreMatcher.from_lines(["# a comment", "", "   ", "\\#hash.txt", "*.tmp"])
    assert len(matcher.patterns) == 2
    assert matcher.is_ignored(tmp_path / "#hash.txt", tmp_path)
    assert matcher.is_ignored(tmp_path / "x.tmp", tmp_path)
    assert not matcher.is_ignored(tmp_path / "keep.py", tmp_path)


def test_parse_pattern_fields():
    pattern = parse_pattern("!build/")
    assert pattern is not None and pattern.negated and pattern.dir_only
    plain = parse_pattern("/rooted.txt")
    assert plain is not None and plain.anchored and not plain.negated
    assert parse_pattern("# comment") is None
    assert parse_pattern("") is None


def test_missing_gitignore_matches_nothing(tmp_path):
    matcher = load_matcher(tmp_path)
    (tmp_path / "anything.log").write_text("x\n", encoding="utf-8")
    assert not matcher.is_ignored(tmp_path / "anything.log", tmp_path)
    assert matcher.walk_files(tmp_path) == ["anything.log"]


def test_parent_dir_exclusion_blocks_reinclude_in_walk(tmp_path):
    # git's rule: !file.log inside an excluded directory stays excluded
    # during a walk unless the directory itself is re-included.
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "important.log").write_text("x\n", encoding="utf-8")
    (tmp_path / "keep.py").write_text("y\n", encoding="utf-8")
    matcher = _matcher(tmp_path, ["build/", "!build/important.log"])
    walked = matcher.walk_files(tmp_path)
    assert "build/important.log" not in walked
    assert "keep.py" in walked
