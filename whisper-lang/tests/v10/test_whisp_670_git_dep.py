"""WHISP-670 acceptance: git-URL dependency fetcher.

Run: python -m pytest tests/v10/test_whisp_670_git_dep.py -q
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.git_dep import (  # noqa: E402
    PASS_TOKEN, GitCheckout, GitError, GitFetcher, GitSpec, GitUnavailable,
    git_available, parse_git_spec,
)

MODULE = ROOT / "whisper_lang" / "pkg" / "git_dep.py"
needs_git = pytest.mark.skipif(not git_available(), reason="git not installed")


# --- spec parsing -------------------------------------------------------------

def test_parse_plain_url():
    spec = parse_git_spec("https://github.com/acme/widgets.git")
    assert spec.url == "https://github.com/acme/widgets.git"
    assert spec.ref is None and spec.kind == "default"


def test_parse_strips_git_prefix():
    assert parse_git_spec("git+https://example.com/a.git").url == "https://example.com/a.git"


def test_parse_at_tag():
    spec = parse_git_spec("git+https://example.com/a.git@v1.2.0")
    assert (spec.ref, spec.kind) == ("v1.2.0", "ref")


def test_parse_at_sha_becomes_rev():
    spec = parse_git_spec("git+https://example.com/a.git@3f2a1b9c")
    assert (spec.ref, spec.kind) == ("3f2a1b9c", "rev")


def test_parse_fragment_rev():
    spec = parse_git_spec("git+https://example.com/a.git#rev=abcdef1")
    assert (spec.ref, spec.kind) == ("abcdef1", "rev")


def test_parse_query_tag_and_branch():
    assert parse_git_spec("git+https://example.com/a.git?tag=v1").kind == "tag"
    assert parse_git_spec("git+https://example.com/a.git?branch=main").kind == "branch"


def test_parse_subdirectory():
    spec = parse_git_spec("git+https://example.com/a.git#path=crates/core")
    assert spec.subdirectory == "crates/core"


def test_parse_name_is_carried():
    assert parse_git_spec("https://example.com/a.git", name="widgets").name == "widgets"


def test_at_sign_in_path_is_not_a_ref():
    spec = parse_git_spec("https://example.com/group@v2/repo.git")
    assert spec.ref is None
    assert spec.url == "https://example.com/group@v2/repo.git"


def test_parse_file_url():
    assert parse_git_spec("file:///tmp/repo.git").url == "file:///tmp/repo.git"


def test_spec_str_roundtrip():
    assert str(parse_git_spec("git+https://example.com/a.git#rev=abcdef1")) == \
        "git+https://example.com/a.git#rev=abcdef1"


# --- spec rejections ----------------------------------------------------------

@pytest.mark.parametrize("spec", [
    "",
    "git+-uhttps://evil.example.com/x.git",
    "git+ext::sh -c whoami",
    "git+ftp://example.com/x.git",
    "git+https://user:pw@example.com/x.git",
    "git+https://example.com/a.git#rev=notahash",
    "git+https://example.com/a.git#rev=abc",
    "git+https://example.com/a.git@main~1",
    "git+https://example.com/a.git#rev=abcdef1x",
    "git+https://example.com/a.git@ma..in",
    "git+https://example.com/a.git@branch.lock",
    "git+https://example.com/a.git@-force",
    "git+https://example.com/a.git#wat=1",
    "git+https://example.com/a.git?rev=abc&tag=v1",
    "git+https://example.com/a.git#path=../escape",
    "git+https://example.com/a.git#path=/abs",
    "git+https://",
    "relative/path/repo",
    "https://example.com/a b.git",
])
def test_parse_rejects_unsafe_specs(spec):
    with pytest.raises(GitError):
        parse_git_spec(spec)


def test_error_messages_name_the_problem():
    with pytest.raises(GitError) as exc:
        parse_git_spec("git+ext::sh -c whoami")
    assert "ext::" in str(exc.value)


# --- repository fixture -------------------------------------------------------

def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t",
                           *args], cwd=str(repo), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("git-dep-repo")
    _git(root, "init", "-q", "-b", "main")
    (root / "whisper.toml").write_text(
        '[package]\nname = "widgets"\nversion = "1.0.0"\nentry = "main.wh"\n',
        encoding="utf-8")
    (root / "main.wh").write_text("fn main():\n    print(1)\n", encoding="utf-8")
    (root / "sub").mkdir()
    (root / "sub" / "part.wh").write_text("fn part():\n    return 1\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "v1")
    _git(root, "tag", "v1.0.0")
    v1 = _git(root, "rev-parse", "HEAD")

    (root / "extra.wh").write_text("fn extra():\n    return 2\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "v2")
    v2 = _git(root, "rev-parse", "HEAD")
    _git(root, "tag", "v2.0.0")

    _git(root, "checkout", "-q", "-b", "feature")
    (root / "feature.wh").write_text("fn feature():\n    return 3\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "feature")
    _git(root, "checkout", "-q", "main")

    return {"path": root, "url": root.as_uri(), "v1": v1, "v2": v2}


@pytest.fixture()
def fetcher(tmp_path: Path):
    return GitFetcher(cache_dir=tmp_path / "cache", timeout=120)


# --- fetching -----------------------------------------------------------------

@needs_git
def test_fetch_tag_pins_commit(repo, fetcher):
    checkout = fetcher.fetch(f"git+{repo['url']}@v1.0.0", name="widgets")
    assert checkout.rev == repo["v1"]
    assert checkout.requested_ref == "v1.0.0"
    assert (checkout.path / "main.wh").read_text(encoding="utf-8").startswith("fn main")


@needs_git
def test_fetch_default_branch(repo, fetcher):
    checkout = fetcher.fetch(f"git+{repo['url']}", name="widgets")
    assert checkout.rev == repo["v2"]


@needs_git
def test_fetch_branch(repo, fetcher):
    checkout = fetcher.fetch(f"git+{repo['url']}?branch=feature", name="widgets")
    assert (checkout.path / "feature.wh").is_file()


@needs_git
def test_fetch_pinned_rev(repo, fetcher):
    checkout = fetcher.fetch(f"git+{repo['url']}#rev={repo['v1']}", name="widgets")
    assert checkout.rev == repo["v1"]
    assert not (checkout.path / "extra.wh").exists()


@needs_git
def test_fetch_short_rev(repo, fetcher):
    checkout = fetcher.fetch(f"git+{repo['url']}#rev={repo['v1'][:8]}", name="widgets")
    assert checkout.rev == repo["v1"]


@needs_git
def test_checkout_has_no_git_metadata(repo, fetcher):
    checkout = fetcher.fetch(f"git+{repo['url']}@v2.0.0", name="widgets")
    assert not (checkout.path / ".git").exists()


@needs_git
def test_keep_git_option(repo, tmp_path: Path):
    fetcher = GitFetcher(cache_dir=tmp_path / "cache", keep_git=True)
    checkout = fetcher.fetch(f"git+{repo['url']}@v2.0.0", name="widgets")
    assert (checkout.path / ".git").is_dir()


@needs_git
def test_tree_hash_recorded(repo, fetcher):
    checkout = fetcher.fetch(f"git+{repo['url']}@v2.0.0", name="widgets")
    assert checkout.tree_sha256 and checkout.tree_sha256.startswith("sha256:")


@needs_git
def test_tree_hash_matches_copy(repo, fetcher):
    from whisper_lang.pkg.lockfile_v2 import hash_tree
    checkout = fetcher.fetch(f"git+{repo['url']}@v2.0.0", name="widgets")
    assert hash_tree(checkout.path) == checkout.tree_sha256


@needs_git
def test_subdirectory_checkout(repo, fetcher):
    checkout = fetcher.fetch(f"git+{repo['url']}#path=sub", name="widgets")
    assert checkout.path.name == "sub"
    assert (checkout.path / "part.wh").is_file()


@needs_git
def test_missing_subdirectory_is_an_error(repo, fetcher):
    with pytest.raises(GitError):
        fetcher.fetch(f"git+{repo['url']}#path=missing", name="widgets")


@needs_git
def test_custom_dest_dir(repo, tmp_path: Path):
    dest = tmp_path / "vendor"
    checkout = GitFetcher(cache_dir=tmp_path / "cache").fetch(
        f"git+{repo['url']}@v1.0.0", dest_dir=dest, name="widgets")
    assert checkout.path == dest / "widgets"
    assert checkout.path.is_dir()


@needs_git
def test_name_derived_from_url(repo, fetcher):
    checkout = fetcher.fetch(f"git+{repo['url']}@v1.0.0")
    assert checkout.name == repo["path"].name.lower()
    assert checkout.path.is_dir()


@needs_git
def test_invalid_explicit_name_rejected(repo, fetcher):
    with pytest.raises(GitError):
        fetcher.fetch(f"git+{repo['url']}", name="Bad Name!")


@needs_git
def test_missing_repo_reports_git_error(tmp_path: Path):
    fetcher = GitFetcher(cache_dir=tmp_path / "cache", timeout=60)
    with pytest.raises(GitError):
        fetcher.fetch(f"git+{(tmp_path / 'nope').as_uri()}", name="widgets")


# --- caching / offline --------------------------------------------------------

@needs_git
def test_second_fetch_uses_cache(repo, fetcher):
    first = fetcher.fetch(f"git+{repo['url']}@v1.0.0", name="widgets")
    second = fetcher.fetch(f"git+{repo['url']}@v1.0.0", name="widgets")
    assert first.cached is False
    assert second.cached is True
    assert second.rev == first.rev


@needs_git
def test_cache_reused_across_fetchers(repo, tmp_path: Path):
    fetcher = GitFetcher(cache_dir=tmp_path / "cache")
    fetcher.fetch(f"git+{repo['url']}@v1.0.0", name="widgets")
    again = GitFetcher(cache_dir=tmp_path / "cache").fetch(
        f"git+{repo['url']}@v1.0.0", name="widgets")
    assert again.cached is True


@needs_git
def test_offline_reuse(repo, fetcher):
    fetcher.fetch(f"git+{repo['url']}@v1.0.0", name="widgets")
    offline = GitFetcher(cache_dir=fetcher.cache_dir)
    assert offline.fetch(f"git+{repo['url']}@v1.0.0", name="widgets", offline=True).cached


@needs_git
def test_offline_miss_fails_closed(repo, fetcher):
    with pytest.raises(GitError) as exc:
        fetcher.fetch(f"git+{repo['url']}@v1.0.0", name="widgets", offline=True)
    assert "offline" in str(exc.value)


@needs_git
def test_offline_wrong_ref_miss(repo, fetcher):
    fetcher.fetch(f"git+{repo['url']}@v1.0.0", name="widgets")
    with pytest.raises(GitError):
        fetcher.fetch(f"git+{repo['url']}@v2.0.0", name="widgets", offline=True)


@needs_git
def test_cache_invalidated_when_url_changes(repo, fetcher, tmp_path: Path):
    fetcher.fetch(f"git+{repo['url']}@v1.0.0", name="widgets")
    other = tmp_path / "other"
    subprocess.run(["git", "clone", "-q", str(repo["path"]), str(other)], check=True)
    checkout = fetcher.fetch(f"git+{other.as_uri()}@v1.0.0", name="widgets")
    assert checkout.cached is False


@needs_git
def test_cached_checkout_is_complete(repo, fetcher):
    fetcher.fetch(f"git+{repo['url']}@v2.0.0", name="widgets")
    cached = fetcher.fetch(f"git+{repo['url']}@v2.0.0", name="widgets")
    assert (cached.path / "whisper.toml").is_file()
    assert (cached.path / "extra.wh").is_file()


# --- network policy -----------------------------------------------------------

def test_network_disabled_refuses_remote():
    fetcher = GitFetcher(allow_network=False)
    with pytest.raises(GitError):
        fetcher.fetch("git+https://example.com/x.git", name="widgets")


def test_network_disabled_allows_file_urls(repo, tmp_path: Path):
    fetcher = GitFetcher(cache_dir=tmp_path / "cache", allow_network=False)
    assert fetcher.fetch(f"git+{repo['url']}@v1.0.0", name="widgets").rev == repo["v1"]


def test_missing_git_executable_raises_unavailable(tmp_path: Path):
    fetcher = GitFetcher(cache_dir=tmp_path / "cache",
                         git_executable="definitely-not-a-real-git-binary")
    with pytest.raises(GitUnavailable):
        fetcher.fetch("git+https://example.com/x.git", name="widgets")


# --- misc ---------------------------------------------------------------------

def test_checkout_to_dict(repo):
    checkout = GitCheckout(name="widgets", url=repo["url"], path=Path("x"),
                           rev=repo["v1"], tree_sha256="sha256:abc")
    payload = checkout.to_dict()
    assert payload["name"] == "widgets"
    assert payload["rev"] == repo["v1"]
    assert payload["cached"] is False


def test_spec_defaults():
    spec = GitSpec("https://example.com/a.git")
    assert spec.kind == "default" and spec.ref is None


def test_pass_token():
    assert PASS_TOKEN == "WHISP-670 PASS"


@needs_git
def test_cli_self_check_passes():
    proc = subprocess.run([sys.executable, str(MODULE)], capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert PASS_TOKEN in proc.stdout
    assert "FAIL" not in proc.stdout


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
