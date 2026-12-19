"""WHISP-670: git-URL dependency fetcher (``git = "https://..."``).

``whisper.toml`` normally pins versions from a registry. Some packages only
exist as a repository, so this module turns a git spec into a reproducible
checkout::

    [dependencies]
    widgets = { git = "https://github.com/acme/widgets.git", tag = "v1.2.0" }
    helpers = { git = "https://github.com/acme/helpers.git", rev = "3f2a1b9c" }

The same information can be written as a single string::

    git+https://github.com/acme/widgets.git@v1.2.0
    git+https://github.com/acme/helpers.git#rev=3f2a1b9c

What the fetcher guarantees:

* **Argument-injection proof** — URLs and refs are validated and passed after
  ``--``; a "URL" that starts with ``-`` can never become a git option.
* **Transport allow-list** — ``https``, ``http``, ``ssh``, ``git`` and
  ``file`` only. Git's ``ext::`` (which runs shell commands) is refused, as
  is any URL carrying credentials.
* **Pinned and verified** — ``rev`` specs must be hex; after checkout the
  module verifies ``git rev-parse HEAD`` really is that commit. Tags and
  branches are resolved to a concrete commit and recorded.
* **Isolated execution** — no terminal prompts, no user/system git config,
  no hooks path, so a hostile repository or a stale ``~/.gitconfig`` cannot
  influence the fetch.
* **Offline reuse** — a cached checkout whose recorded ref/rev matches is
  returned without touching the network; ``offline=True`` fails closed.
* **Clean result** — ``.git`` is removed by default and a sha256 tree hash
  over the checkout is recorded next to it.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

PASS_TOKEN = "WHISP-670 PASS"

__all__ = [
    "PASS_TOKEN", "GitError", "GitUnavailable", "GitSpec", "GitCheckout",
    "GitFetcher", "parse_git_spec", "git_available",
]

_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_REV_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$")
_ALLOWED_SCHEMES = {"https", "http", "ssh", "git", "file"}
_META_FILE = ".whisper-git.json"
_RUN_TIMEOUT = 180


class GitError(ValueError):
    """Raised for invalid specs, unsafe URLs, and failed git operations."""


class GitUnavailable(GitError):
    """Raised when no usable ``git`` executable is on PATH."""


def git_available(git_executable: str = "git") -> bool:
    try:
        proc = subprocess.run([git_executable, "--version"], capture_output=True,
                              text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


@dataclass(frozen=True)
class GitSpec:
    url: str
    ref: str | None = None
    kind: str = "default"  # default | rev | tag | branch
    name: str | None = None
    subdirectory: str | None = None

    def __str__(self) -> str:
        ref = "" if not self.ref else (f"#rev={self.ref}" if self.kind == "rev"
                                      else f"@{self.ref}")
        return f"git+{self.url}{ref}"


@dataclass
class GitCheckout:
    name: str
    url: str
    path: Path
    rev: str
    requested_ref: str | None = None
    cached: bool = False
    tree_sha256: str | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"name": self.name, "url": self.url, "path": str(self.path),
                "rev": self.rev, "requested_ref": self.requested_ref,
                "cached": self.cached, "tree_sha256": self.tree_sha256}


# --- validation ---------------------------------------------------------------

def _validate_url(url: str) -> None:
    if not url:
        raise GitError("empty git URL")
    if url.startswith("-"):
        raise GitError(f"git URL may not start with '-' (option injection): {url!r}")
    if any(ch in url for ch in "\x00\r\n\t "):
        raise GitError(f"git URL contains whitespace or control characters: {url!r}")
    lowered = url.lower()
    if lowered.startswith("ext::") or "ext::" in lowered:
        raise GitError(f"git ext:: transport runs shell commands and is refused: {url!r}")
    if "::" in url and "://" not in url:
        raise GitError(f"unsupported git transport syntax: {url!r}")

    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme:
        if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
            raise GitError(f"git transport {parsed.scheme!r} is not allowed "
                           f"(allowed: {sorted(_ALLOWED_SCHEMES)})")
        if "@" in parsed.netloc:
            raise GitError(f"git URL embeds credentials (user@host is not allowed): {url!r}")
        if parsed.scheme.lower() != "file" and not parsed.netloc:
            raise GitError(f"git URL has no host: {url!r}")
    elif not (url.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", url)):
        raise GitError(f"git URL must be a URL or an absolute local path: {url!r}")


def _validate_ref(ref: str) -> str:
    if not ref:
        raise GitError("empty git ref")
    if ref.startswith("-"):
        raise GitError(f"git ref may not start with '-' (option injection): {ref!r}")
    if not _REF_RE.match(ref):
        raise GitError(f"invalid git ref {ref!r}")
    if ".." in ref or "//" in ref or ref.endswith(("/", ".", ".lock")):
        raise GitError(f"invalid git ref {ref!r}")
    if any(token in ref for token in ("@{", "^", "~", ":", "?", "*", "[", "\\")):
        raise GitError(f"invalid git ref {ref!r}")
    return ref


def parse_git_spec(text: str, name: str | None = None) -> GitSpec:
    """Parse ``git+URL[@ref]`` / ``git+URL#rev=<sha>`` / ``git+URL?tag=v1``."""
    raw = str(text).strip()
    if not raw:
        raise GitError("empty git dependency spec")
    if raw.startswith("git+"):
        raw = raw[4:]
    elif raw.startswith("-"):
        raise GitError(f"git spec may not start with '-': {text!r}")

    subdir: str | None = None
    ref: str | None = None
    kind = "default"

    if "#" in raw:
        raw, _, fragment = raw.partition("#")
        params = urllib.parse.parse_qs(fragment)
        for key in ("rev", "tag", "branch", "path", "subdir"):
            if key in params:
                value = params[key][0]
                if key == "rev":
                    kind, ref = "rev", value
                elif key == "tag":
                    kind, ref = "tag", value
                elif key == "branch":
                    kind, ref = "branch", value
                else:
                    subdir = value
        unknown = set(params) - {"rev", "tag", "branch", "path", "subdir"}
        if unknown:
            raise GitError(f"unknown git spec fragment keys: {sorted(unknown)}")

    if "?" in raw:
        raw, _, query = raw.partition("?")
        params = urllib.parse.parse_qs(query)
        for key in ("rev", "tag", "branch"):
            if key in params:
                if ref is not None:
                    raise GitError("git spec pins its ref twice")
                kind, ref = ("rev" if key == "rev" else key), params[key][0]
        unknown = set(params) - {"rev", "tag", "branch"}
        if unknown:
            raise GitError(f"unknown git spec query keys: {sorted(unknown)}")

    if ref is None and "@" in raw:
        head, _, tail = raw.rpartition("@")
        # `https://host/a@b/repo` has '@' in the path, not a ref.
        if "/" not in tail and head:
            raw, ref = head, tail

    _validate_url(raw)
    if ref is not None:
        if kind == "rev":
            if not _REV_RE.match(ref):
                raise GitError(f"git rev must be 7-40 hex characters, got {ref!r}")
        else:
            _validate_ref(ref)
            if kind == "default":
                kind = "rev" if _REV_RE.match(ref) else "ref"
    if subdir is not None:
        if subdir.startswith("/") or ".." in Path(subdir).parts:
            raise GitError(f"git subdirectory escapes the repository: {subdir!r}")

    return GitSpec(url=raw, ref=ref, kind=kind, name=name, subdirectory=subdir)


# --- fetcher ------------------------------------------------------------------

class GitFetcher:
    """Clone git dependencies into ``cache_dir`` with pinned, verified revs."""

    def __init__(self, cache_dir: str | os.PathLike[str] | None = None,
                 *, allow_local: bool = True, keep_git: bool = False,
                 git_executable: str = "git", timeout: int = _RUN_TIMEOUT,
                 allow_network: bool = True):
        self.cache_dir = Path(cache_dir or Path(tempfile.gettempdir()) / "whisper-git-cache")
        self.allow_local = allow_local
        self.keep_git = keep_git
        self.git_executable = git_executable
        self.timeout = timeout
        self.allow_network = allow_network

    # -- process plumbing --
    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update({
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "echo",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_ALLOW_PROTOCOL": "https:http:file:git:ssh",
            "GIT_SSH_COMMAND": "ssh -oBatchMode=yes -oStrictHostKeyChecking=yes",
        })
        return env

    def _git(self, args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
        cmd = [self.git_executable, "-c", "core.hooksPath=", "-c", "advice.detachedHead=false",
               *args]
        try:
            proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True,
                                  capture_output=True, env=self._env(), timeout=self.timeout)
        except FileNotFoundError as exc:
            raise GitUnavailable(f"git executable not found: {self.git_executable}") from exc
        except subprocess.TimeoutExpired as exc:
            raise GitError(f"git {args[0]} timed out after {self.timeout}s") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            raise GitError(f"git {args[0]} failed ({proc.returncode}): "
                           f"{detail[-1] if detail else 'no output'}")
        return proc

    def _rev_of(self, path: Path) -> str:
        return self._git(["rev-parse", "HEAD"], cwd=path).stdout.strip()

    # -- cache --
    def _meta_path(self, dest: Path) -> Path:
        # Kept beside the checkout, not inside it, so the recorded tree hash
        # covers the dependency's own files and nothing else.
        return dest.parent / f".{dest.name}.whisper-git.json"

    def _read_meta(self, path: Path) -> dict:
        meta_path = self._meta_path(path)
        if not meta_path.is_file():
            return {}
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _cache_hit(self, spec: GitSpec, dest: Path, offline: bool) -> GitCheckout | None:
        if not dest.is_dir():
            return None
        meta = self._read_meta(dest)
        if not meta or meta.get("url") != spec.url:
            return None
        if spec.ref:
            if spec.kind == "rev":
                if not str(meta.get("rev", "")).lower().startswith(spec.ref.lower()):
                    return None
            elif meta.get("requested_ref") != spec.ref:
                return None
        if not self.keep_git and (dest / ".git").is_dir():
            return None  # a previous run kept .git; not usable as a clean cache entry
        if offline and not meta.get("rev"):
            return None
        return GitCheckout(name=spec.name or dest.name, url=spec.url, path=dest,
                           rev=str(meta["rev"]), requested_ref=meta.get("requested_ref"),
                           cached=True, tree_sha256=meta.get("tree_sha256"), meta=meta)

    # -- fetch --
    def fetch(self, spec: GitSpec | str, dest_dir: str | os.PathLike[str] | None = None,
              *, name: str | None = None, offline: bool = False) -> GitCheckout:
        parsed = spec if isinstance(spec, GitSpec) else parse_git_spec(spec, name=name)
        if parsed.name is None and name is not None:
            parsed = GitSpec(parsed.url, parsed.ref, parsed.kind, name, parsed.subdirectory)
        if parsed.name is not None and not _NAME_RE.match(parsed.name):
            raise GitError(f"dependency name {parsed.name!r} must match [a-z][a-z0-9_-]*")

        root = Path(dest_dir) if dest_dir is not None else self.cache_dir
        pkg_name = parsed.name or self._derive_name(parsed.url)
        dest = root / pkg_name
        root.mkdir(parents=True, exist_ok=True)
        root_resolved = root.resolve()
        if root_resolved not in dest.resolve().parents:
            raise GitError(f"checkout path escapes the target directory: {dest}")

        cached = self._cache_hit(parsed, dest, offline)
        if cached is not None:
            return cached
        if offline:
            raise GitError(f"offline mode: {parsed} is not cached at {dest}")
        if not self.allow_network and not parsed.url.lower().startswith("file:"):
            raise GitError("network access is disabled for this fetcher")

        staging = Path(tempfile.mkdtemp(prefix=".whisper-git-", dir=str(root)))
        try:
            rev = self._clone(parsed, staging)
            if parsed.kind == "rev" and not rev.lower().startswith(parsed.ref.lower()):
                raise GitError(f"checked out {rev} but {parsed.ref} was requested")
            tree_sha = None
            if not self.keep_git:
                self._strip_git(staging)
            from whisper_lang.pkg.lockfile_v2 import hash_tree
            tree_sha = hash_tree(staging)
            meta = {"url": parsed.url, "requested_ref": parsed.ref, "rev": rev,
                    "tree_sha256": tree_sha, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                         time.gmtime())}
            if dest.exists():
                _rmtree(dest)
            os.replace(staging, dest)
            self._meta_path(dest).write_text(json.dumps(meta, indent=2) + "\n",
                                             encoding="utf-8")
        except BaseException:
            _rmtree(staging)
            raise

        checkout = GitCheckout(name=pkg_name, url=parsed.url, path=dest, rev=rev,
                               requested_ref=parsed.ref, cached=False,
                               tree_sha256=tree_sha, meta=meta)
        if parsed.subdirectory:
            checkout.path = dest / parsed.subdirectory
            if not checkout.path.is_dir():
                raise GitError(f"subdirectory {parsed.subdirectory!r} is missing in {parsed.url}")
        return checkout

    def _clone(self, spec: GitSpec, staging: Path) -> str:
        if spec.kind == "rev":
            self._git(["init", "-q", str(staging)])
            self._git(["remote", "add", "origin", spec.url], cwd=staging)
            try:
                self._git(["fetch", "-q", "--depth", "1", "origin", spec.ref], cwd=staging)
                self._git(["checkout", "-q", "FETCH_HEAD"], cwd=staging)
            except GitError:
                # Servers may refuse fetching a bare sha; fall back to a full fetch.
                self._git(["fetch", "-q", "--tags", "origin"], cwd=staging)
                self._git(["checkout", "-q", str(spec.ref)], cwd=staging)
        else:
            args = ["clone", "-q", "--depth", "1"]
            if spec.ref:
                args += ["--branch", str(spec.ref)]
            args += ["--", spec.url, str(staging)]
            self._git(args)
        return self._rev_of(staging)

    def _strip_git(self, path: Path) -> None:
        git_dir = path / ".git"
        if git_dir.is_dir():
            _rmtree(git_dir)

    @staticmethod
    def _derive_name(url: str) -> str:
        tail = url.rstrip("/").rsplit("/", 1)[-1]
        if tail.endswith(".git"):
            tail = tail[:-4]
        slug = re.sub(r"[^a-z0-9_-]+", "-", tail.lower()).strip("-_")
        if not slug or not slug[0].isalpha():
            raise GitError(f"cannot derive a package name from {url!r}; pass name=...")
        return slug


def _rmtree(path: Path) -> None:
    import shutil
    import stat as _stat

    def _on_error(func, target, exc_info):
        os.chmod(target, _stat.S_IWRITE)
        func(target)

    shutil.rmtree(path, onerror=_on_error)


# --- self-check CLI -----------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Self-check against a real local repository: tags, revs, offline, abuse."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not git_available():
        print("git executable not available; cannot run the WHISP-670 self-check")
        return 1

    results: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="whisp670-") as tmp:
        root = Path(tmp)
        repo = root / "repo"
        repo.mkdir()

        def run(args: list[str]) -> None:
            proc = subprocess.run(["git", "-c", "user.email=a@b.c", "-c", "user.name=t",
                                   *args], cwd=str(repo), capture_output=True, text=True)
            if proc.returncode:
                raise SystemExit(f"git {' '.join(args)} failed: {proc.stderr}")

        run(["init", "-q"])
        (repo / "whisper.toml").write_text(
            '[package]\nname = "widgets"\nversion = "1.0.0"\nentry = "main.wh"\n',
            encoding="utf-8")
        (repo / "main.wh").write_text("fn main():\n    print(1)\n", encoding="utf-8")
        run(["add", "."])
        run(["commit", "-q", "-m", "v1"])
        run(["tag", "v1.0.0"])
        first_rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                                   text=True).stdout.strip()
        (repo / "extra.wh").write_text("fn extra():\n    return 2\n", encoding="utf-8")
        run(["add", "."])
        run(["commit", "-q", "-m", "v2"])

        url = repo.as_uri()
        fetcher = GitFetcher(cache_dir=root / "cache", timeout=120)

        tag_checkout = fetcher.fetch(parse_git_spec(f"git+{url}@v1.0.0", name="widgets"))
        results["tag checkout resolves to tagged commit"] = (
            tag_checkout.rev == first_rev and (tag_checkout.path / "main.wh").is_file())
        results["git metadata stripped"] = not (tag_checkout.path / ".git").exists()

        rev_checkout = fetcher.fetch(parse_git_spec(f"git+{url}#rev={first_rev[:12]}",
                                                    name="widgets"))
        results["rev checkout pinned"] = rev_checkout.rev == first_rev
        results["tree hash recorded"] = bool(rev_checkout.tree_sha256
                                             and rev_checkout.tree_sha256.startswith("sha256:"))

        cached = fetcher.fetch(parse_git_spec(f"git+{url}@v1.0.0", name="widgets"))
        results["second fetch is cached"] = cached.cached is True

        offline = GitFetcher(cache_dir=root / "cache")
        results["offline reuse works"] = offline.fetch(
            f"git+{url}@v1.0.0", name="widgets", offline=True).cached
        try:
            offline.fetch(f"git+{url}@v2.0.0", name="widgets", offline=True)
        except GitError:
            results["offline miss fails closed"] = True
        else:
            results["offline miss fails closed"] = False

        for label, spec in {
            "option injection refused": "git+-uhttps://evil.example.com/x.git",
            "ext transport refused": "git+ext::sh -c whoami",
            "credentials refused": "git+https://user:pw@example.com/x.git",
            "bad scheme refused": "git+ftp://example.com/x.git",
            "bad rev refused": "git+https://example.com/x.git#rev=notahash",
            "bad ref chars refused": "git+https://example.com/x.git@main~1",
        }.items():
            try:
                parse_git_spec(spec)
            except GitError:
                results[label] = True
            else:
                results[label] = False

    for label, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {label}")
    if all(results.values()):
        print(PASS_TOKEN)
        return 0
    print("WHISP-670 FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
