"""APEX-093 acceptance: every claim carries verified file/URL provenance."""
import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.planning.specialist_researcher import (  # noqa: E402
    ResearchError,
    ResearchSpecialist,
)


@pytest.fixture()
def researcher(tmp_path):
    return ResearchSpecialist(tmp_path / "ws")


def _write(researcher, rel, text):
    p = researcher.workspace / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def test_file_findings_carry_provenance_and_verify(researcher):
    _write(researcher, "docs/report.md",
           "# Report\nThe rocket reached orbit at dawn.\nUnrelated line.\nSecond orbit fact here.\n")
    findings = researcher.find_in_file("docs/report.md", "orbit")
    assert len(findings) == 2
    f = findings[0]
    assert f.source_kind == "file" and f.locator == "docs/report.md:2"
    assert f.excerpt_sha256 == hashlib.sha256(f.excerpt.encode()).hexdigest()
    assert researcher.verify_finding(f) is True
    assert f.verify(researcher) is True


def test_tampered_file_fails_verification(researcher):
    p = _write(researcher, "docs/fact.txt", "the cache is warm\n")
    findings = researcher.find_in_file("docs/fact.txt", "cache")
    assert findings and researcher.verify_finding(findings[0]) is True
    p.write_text("the cache is COLD\n")  # tamper after retrieval
    assert researcher.verify_finding(findings[0]) is False


def test_claim_requires_verified_finding(researcher):
    _write(researcher, "a.txt", "sky is blue\n")
    findings = researcher.find_in_file("a.txt", "sky")
    report = researcher.build_report("sky color", findings)
    rec = researcher.add_claim(report, "the sky is blue", findings[0])
    assert rec.claim == "the sky is blue" and report.accepted_claims == [rec]
    # Forged finding (wrong hash) is rejected.
    forged = findings[0]
    forged.excerpt_sha256 = "0" * 64
    with pytest.raises(ResearchError):
        researcher.add_claim(report, "forged claim", forged)


def test_url_findings_with_injected_fetcher(tmp_path):
    page = ("<html><body><p>Alpha leads the race.</p>"
            "<p>Beta follows in second place.</p></body></html>")

    def fetcher(url, timeout):
        assert url == "https://example.test/news"
        return page

    r = ResearchSpecialist(tmp_path / "ws", fetcher=fetcher)
    findings = r.find_in_url("https://example.test/news", "Alpha leads")
    assert findings and findings[0].source_kind == "url"
    assert findings[0].locator == "https://example.test/news"
    assert "Alpha leads the race" in findings[0].excerpt
    assert r.verify_finding(findings[0]) is True


def test_url_failures_are_typed(tmp_path):
    r = ResearchSpecialist(tmp_path / "ws")
    with pytest.raises(ResearchError):
        r.find_in_url("ftp://nope", "x")

    def boom(url, timeout):
        raise OSError("network down")

    r2 = ResearchSpecialist(tmp_path / "ws", fetcher=boom)
    with pytest.raises(ResearchError) as ei:
        r2.find_in_url("https://example.test/x", "query")
    assert ei.value.code == "FETCH_FAILED"


def test_read_only_and_workspace_jail(researcher):
    researcher.register_read_tool("read_file", lambda path="": Path(path).read_text())
    with pytest.raises(ResearchError):
        researcher.register_read_tool("write_file", lambda **kw: None)
    with pytest.raises(ResearchError):
        researcher.execute_tool("write_file", {})
    with pytest.raises(ResearchError):
        researcher.find_in_file("../outside.txt", "x")
    with pytest.raises(ResearchError):
        researcher.find_in_file("missing.txt", "x")


def test_no_hits_gives_no_findings(researcher):
    _write(researcher, "a.txt", "nothing relevant here\n")
    assert researcher.find_in_file("a.txt", "absent-term") == []
    report = researcher.build_report("absent-term", [])
    assert report.unverified() == [] and report.accepted_claims == []


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: every claim carries verified file/URL provenance; tampering detected")
        print("APEX-093 PASS: research specialist agent with provenance")
    raise SystemExit(rc)
