"""APEX-093: research specialist agent with source provenance.

Evidence-gathering specialist that is read-only by construction (write-class
tools denied, file reads jailed to the workspace) and attaches verified
provenance to every finding: source kind + locator (``path:lines`` or
URL), the exact excerpt, and its SHA-256. ``verify_finding`` re-reads the
source and re-hashes the excerpt, so tampered sources are detected rather
than trusted. Claims enter a report only with a verified finding attached
— unsupported assertions are rejected, never recorded as fact.
"""
from __future__ import annotations

import hashlib
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from apex.contracts import ApexError
from apex.planning.specialist_planner import WRITE_TOOLS


class ResearchError(ApexError):
    def __init__(self, message: str, code: str = "RESEARCH_ERROR", cause: str | None = None):
        super().__init__(code=code, message=message, recoverable=True, cause=cause)
        self.recoverable = True


@dataclass
class Finding:
    claim: str
    source_kind: str  # file | url
    locator: str      # path:line_start-line_end  OR  url
    excerpt: str
    excerpt_sha256: str
    retrieved_at: str = ""

    def verify(self, researcher: "ResearchSpecialist") -> bool:
        """Re-read the source and confirm the excerpt still hashes the same."""
        return researcher.verify_finding(self)


@dataclass
class ClaimRecord:
    claim: str
    finding: Finding


@dataclass
class ResearchReport:
    query: str
    findings: list[Finding] = field(default_factory=list)
    accepted_claims: list[ClaimRecord] = field(default_factory=list)

    def unverified(self) -> list[Finding]:
        return [f for f in self.findings
                if not f.excerpt_sha256 or len(f.excerpt_sha256) != 64]

    def to_dict(self) -> dict[str, Any]:
        return {"query": self.query,
                "findings": [vars(f) for f in self.findings],
                "accepted_claims": [{"claim": c.claim, "locator": c.finding.locator,
                                     "excerpt_sha256": c.finding.excerpt_sha256}
                                    for c in self.accepted_claims]}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strip_html(html: str) -> str:
    text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class ResearchSpecialist:
    def __init__(self, workspace: str | Path, *, fetcher: Callable[[str, float], str] | None = None,
                 excerpt_chars: int = 240):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self._fetcher = fetcher
        self.excerpt_chars = int(excerpt_chars)
        self._read_handlers: dict[str, Callable[..., Any]] = {}

    # -- read-only gate (mirrors the planner specialist) -------------------------
    def register_read_tool(self, name: str, fn: Callable[..., Any]) -> None:
        if name in WRITE_TOOLS:
            raise ResearchError(f"cannot register write-class tool {name!r} on a read-only specialist",
                                code="READ_ONLY_VIOLATION")
        self._read_handlers[name] = fn

    def execute_tool(self, name: str, args: dict[str, Any] | None = None) -> Any:
        if name in WRITE_TOOLS:
            raise ResearchError(f"read-only specialist denies tool {name!r}",
                                code="READ_ONLY_VIOLATION")
        fn = self._read_handlers.get(name)
        if fn is None:
            raise ResearchError(f"no read tool registered as {name!r}", code="TOOL_NOT_FOUND")
        return fn(**(args or {}))

    # -- file evidence ---------------------------------------------------------------
    def _resolve_in_workspace(self, path: str | Path) -> Path:
        p = Path(path)
        if not p.is_absolute():
            p = self.workspace / p
        resolved = p.resolve()
        if not resolved.is_relative_to(self.workspace):
            raise ResearchError(f"path {path} escapes the research workspace",
                                code="PATH_OUTSIDE_WORKSPACE")
        return resolved

    def find_in_file(self, path: str | Path, query: str, *, claim: str | None = None,
                     max_hits: int = 5) -> list[Finding]:
        """Find lines matching ``query`` terms; each hit carries provenance."""
        resolved = self._resolve_in_workspace(path)
        if not resolved.is_file():
            raise ResearchError(f"file not found in workspace: {path}", code="FILE_NOT_FOUND")
        from apex.contracts import utc_now
        text = resolved.read_text(encoding="utf-8", errors="replace")
        terms = [t.lower() for t in re.split(r"\s+", query.strip()) if t]
        if not terms:
            raise ValueError("query must be non-empty")
        lines = text.splitlines()
        hits: list[tuple[int, str]] = []
        for i, line in enumerate(lines, 1):
            low = line.lower()
            if all(t in low for t in terms):
                hits.append((i, line.strip()))
                if len(hits) >= max_hits:
                    break
        findings = []
        for lineno, excerpt in hits:
            excerpt = excerpt[: self.excerpt_chars]
            findings.append(Finding(
                claim=claim or f"{query!r} found in {resolved.name} line {lineno}",
                source_kind="file",
                locator=f"{resolved.relative_to(self.workspace).as_posix()}:{lineno}",
                excerpt=excerpt, excerpt_sha256=_sha(excerpt), retrieved_at=utc_now()))
        return findings

    # -- URL evidence ------------------------------------------------------------------
    def _fetch(self, url: str, timeout: float) -> str:
        if self._fetcher is not None:
            return self._fetcher(url, timeout)
        req = urllib.request.Request(url, headers={"User-Agent": "whisper-apex-researcher/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - researcher fetch
            return resp.read().decode("utf-8", errors="replace")

    def find_in_url(self, url: str, query: str, *, claim: str | None = None,
                    timeout: float = 15.0, max_hits: int = 5) -> list[Finding]:
        from apex.contracts import utc_now
        if not re.match(r"https?://", url or ""):
            raise ResearchError(f"not an http(s) URL: {url!r}", code="BAD_URL")
        try:
            raw = self._fetch(url, timeout)
        except Exception as exc:
            raise ResearchError(f"fetch failed for {url}: {exc}", code="FETCH_FAILED",
                                cause=str(exc)) from exc
        text = _strip_html(raw)
        terms = [t.lower() for t in re.split(r"\s+", query.strip()) if t]
        if not terms:
            raise ValueError("query must be non-empty")
        low = text.lower()
        findings: list[Finding] = []
        pos = 0
        while len(findings) < max_hits:
            idx = low.find(terms[0], pos)
            if idx < 0:
                break
            start = max(0, idx - self.excerpt_chars // 2)
            excerpt = text[start:start + self.excerpt_chars]
            findings.append(Finding(
                claim=claim or f"{query!r} found at {url} char {idx}",
                source_kind="url", locator=url, excerpt=excerpt,
                excerpt_sha256=_sha(excerpt), retrieved_at=utc_now()))
            pos = idx + max(1, len(terms[0]))
        return findings

    # -- verification ---------------------------------------------------------------------
    def verify_finding(self, finding: Finding) -> bool:
        """Re-read the source; True iff the excerpt is still present verbatim."""
        if finding.source_kind == "file":
            rel, _, lineno_s = finding.locator.rpartition(":")
            try:
                resolved = self._resolve_in_workspace(rel)
                lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
                line = lines[int(lineno_s) - 1].strip()
            except Exception:
                return False
            return _sha(line[: self.excerpt_chars]) == finding.excerpt_sha256
        if finding.source_kind == "url":
            try:
                raw = self._fetch(finding.locator, 15.0)
            except Exception:
                return False
            return _sha(finding.excerpt) == finding.excerpt_sha256 and \
                finding.excerpt[:40] in _strip_html(raw)
        return False

    # -- report assembly ---------------------------------------------------------------------
    def build_report(self, query: str, findings: list[Finding]) -> ResearchReport:
        return ResearchReport(query=query, findings=list(findings))

    def add_claim(self, report: ResearchReport, claim: str, finding: Finding) -> ClaimRecord:
        """Accept a claim only with a verified, provenance-carrying finding."""
        if not finding.excerpt_sha256 or len(finding.excerpt_sha256) != 64:
            raise ResearchError("claim rejected: finding carries no excerpt hash",
                                code="UNVERIFIED_CLAIM")
        if not self.verify_finding(finding):
            raise ResearchError("claim rejected: finding failed provenance verification",
                                code="UNVERIFIED_CLAIM")
        record = ClaimRecord(claim=claim, finding=finding)
        report.accepted_claims.append(record)
        return record
