"""Generate concise Git changelogs with an optional APEX model and offline fallback.

The deterministic path classifies Conventional Commit prefixes and preserves
the original subject so an offline run remains useful and auditable. AI output
is optional, bounded to the selected history, and failures fall back locally.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Sequence

__all__ = [
    "PASS_TOKEN", "ChangelogError", "Commit", "ChangelogResult", "parse_git_log",
    "collect_commits", "fallback_changelog", "generate_changelog", "main",
]

PASS_TOKEN = "WHISP-388 PASS"
_RECORD_SEPARATOR = "\x1e"
_FIELD_SEPARATOR = "\x1f"
_CONVENTIONAL = re.compile(r"^(?P<type>[a-zA-Z][\w-]*)(?:\([^)]+\))?(?P<breaking>!)?:\s*(?P<subject>.+)$")
_SECTIONS = {
    "feat": "Added", "feature": "Added", "fix": "Fixed", "bugfix": "Fixed",
    "perf": "Performance", "refactor": "Changed", "docs": "Documentation",
    "test": "Tests", "build": "Maintenance", "ci": "Maintenance",
    "chore": "Maintenance", "style": "Maintenance", "revert": "Reverted",
}


class ChangelogError(ValueError):
    """Invalid Git history, options or changelog input."""


@dataclass(frozen=True)
class Commit:
    hash: str
    date: str
    subject: str
    body: str = ""

    @property
    def short_hash(self) -> str:
        return self.hash[:7]


@dataclass(frozen=True)
class ChangelogResult:
    markdown: str
    source: str
    warning: str | None = None


def parse_git_log(raw: str) -> list[Commit]:
    """Parse the NUL-safe field/record format emitted by :func:`collect_commits`."""
    if not isinstance(raw, str):
        raise TypeError("Git log output must be text")
    commits: list[Commit] = []
    for record in raw.split(_RECORD_SEPARATOR):
        record = record.strip("\r\n")
        if not record:
            continue
        fields = record.split(_FIELD_SEPARATOR, 3)
        if len(fields) != 4:
            raise ChangelogError(f"malformed git log record {len(commits) + 1}")
        commit_hash, date, subject, body = fields
        if not re.fullmatch(r"[0-9a-fA-F]{7,64}", commit_hash):
            raise ChangelogError(f"invalid commit hash in record {len(commits) + 1}")
        try:
            datetime.fromisoformat(date.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ChangelogError(f"invalid commit date in record {len(commits) + 1}") from exc
        if not subject.strip():
            raise ChangelogError(f"empty commit subject in record {len(commits) + 1}")
        commits.append(Commit(commit_hash.lower(), date.strip(), subject.strip(), body.strip()))
    return commits


def collect_commits(
    repo: str | Path = ".",
    *,
    since: str | None = None,
    until: str | None = None,
    path: str | None = None,
    limit: int = 200,
) -> list[Commit]:
    """Read recent commits without a shell; path/range options are passed as argv."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 5000:
        raise ChangelogError("limit must be an integer from 1 to 5000")
    args = ["git", "-C", str(Path(repo).resolve()), "log", f"--max-count={limit}",
            "--date=iso-strict", f"--format=%H%x1f%ad%x1f%s%x1f%b%x1e"]
    for flag, value in (("--since", since), ("--until", until)):
        if value:
            if not isinstance(value, str) or "\x00" in value:
                raise ChangelogError(f"invalid {flag} value")
            args.append(f"{flag}={value}")
    if path:
        if not isinstance(path, str) or "\x00" in path:
            raise ChangelogError("invalid path")
        args.extend(["--", path])
    try:
        proc = subprocess.run(args, check=False, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=20)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ChangelogError(f"could not read Git history: {exc}") from exc
    if proc.returncode:
        reason = proc.stderr.strip() or f"git exited {proc.returncode}"
        raise ChangelogError(f"could not read Git history: {reason}")
    return parse_git_log(proc.stdout)


def _safe_line(text: str) -> str:
    return " ".join("".join(c for c in text if c >= " " and c != "\x7f").split())


def fallback_changelog(commits: Iterable[Commit], *, version: str = "Unreleased") -> str:
    """Create a categorized Markdown changelog without a model or network."""
    if not isinstance(version, str) or not version.strip():
        raise ChangelogError("version must be a non-empty string")
    groups: dict[str, list[str]] = {}
    for commit in commits:
        if not isinstance(commit, Commit):
            raise TypeError("commits must contain Commit instances")
        subject = _safe_line(commit.subject)
        parsed = _CONVENTIONAL.match(subject)
        if parsed:
            kind = parsed.group("type").lower()
            section = "Breaking" if parsed.group("breaking") else _SECTIONS.get(kind, "Other")
            text = parsed.group("subject")
        else:
            section, text = "Other", subject
        groups.setdefault(section, []).append(f"- {text} ({commit.short_hash})")
    heading = f"## [{_safe_line(version)}]"
    if not groups:
        return f"{heading}\n\nNo commits found for this range.\n"
    section_order = ["Breaking", "Added", "Fixed", "Changed", "Performance",
                     "Documentation", "Tests", "Reverted", "Maintenance", "Other"]
    body = []
    for section in section_order:
        if section in groups:
            body.extend([f"### {section}", *groups[section], ""])
    return heading + "\n\n" + "\n".join(body).rstrip() + "\n"


def build_prompt(commits: Sequence[Commit], *, version: str = "Unreleased") -> str:
    """Build a compact, attribution-preserving prompt for a changelog model."""
    if not commits:
        raise ChangelogError("cannot ask AI to summarize an empty commit range")
    rows = [f"{item.short_hash} {item.subject}" for item in commits]
    return (
        "Write a concise Markdown changelog for this release. Group user-visible "
        "changes under Added, Fixed, Changed, Performance, or Breaking. Keep each "
        "change factual, preserve commit short hashes in parentheses, omit routine "
        "noise where appropriate, and do not invent features. Output Markdown only.\n\n"
        f"Release: {_safe_line(version)}\nCommits:\n" + "\n".join(rows)
    )


def generate_changelog(
    commits: Sequence[Commit],
    *,
    version: str = "Unreleased",
    ai_fn: Callable[[str], str] | None = None,
) -> ChangelogResult:
    """Generate model-assisted Markdown, transparently falling back on failures."""
    fallback = fallback_changelog(commits, version=version)
    if ai_fn is None:
        return ChangelogResult(fallback, "offline")
    if not commits:
        return ChangelogResult(fallback, "offline")
    try:
        answer = ai_fn(build_prompt(commits, version=version))
        if not isinstance(answer, str) or not answer.strip():
            raise ChangelogError("AI returned an empty changelog")
        cleaned = answer.strip()
        if len(cleaned) > 100_000:
            raise ChangelogError("AI changelog exceeded 100000 characters")
        return ChangelogResult(cleaned + ("\n" if not cleaned.endswith("\n") else ""), "ai")
    except Exception as exc:
        return ChangelogResult(fallback, "offline", f"AI unavailable; used local changelog: {exc}")


def _atlas_completion(prompt: str, *, endpoint: str, model: str, timeout: float = 10.0) -> str:
    base = endpoint.rstrip("/")
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    request = urllib.request.Request(
        url,
        data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                         "temperature": 0.2}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ChangelogError("AI response exceeded 1 MiB")
    payload = json.loads(raw.decode("utf-8"))
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ChangelogError("AI response has no choices[0].message.content") from exc
    if not isinstance(content, str):
        raise ChangelogError("AI response content must be text")
    return content


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="whisper changelog", description="Generate a Git changelog")
    parser.add_argument("--repo", default=".", help="Git repository path")
    parser.add_argument("--since", help="Git date/ref lower bound")
    parser.add_argument("--until", help="Git date/ref upper bound")
    parser.add_argument("--path", help="Limit history to a path")
    parser.add_argument("--limit", type=int, default=200, help="Maximum commits to inspect")
    parser.add_argument("--version", default="Unreleased", help="Release label")
    parser.add_argument("--output", help="Write Markdown to a file instead of stdout")
    parser.add_argument("--ai", action="store_true", help="Ask configured APEX and fall back offline if unavailable")
    parser.add_argument("--model", default=os.environ.get("WHISPER_AI_MODEL", "atlas-default"))
    parser.add_argument("--endpoint", default=os.environ.get("WHISPER_AI_ENDPOINT", "http://127.0.0.1:8787/v1"))
    args = parser.parse_args(argv)
    try:
        commits = collect_commits(args.repo, since=args.since, until=args.until,
                                  path=args.path, limit=args.limit)
        ai_fn = (lambda prompt: _atlas_completion(prompt, endpoint=args.endpoint, model=args.model)) if args.ai else None
        result = generate_changelog(commits, version=args.version, ai_fn=ai_fn)
        if args.output:
            Path(args.output).write_text(result.markdown, encoding="utf-8", newline="\n")
        else:
            print(result.markdown, end="")
        if result.warning:
            print(result.warning, file=sys.stderr)
        return 0
    except (ChangelogError, OSError) as exc:
        print(f"whisper changelog: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
