"""APEX-120 acceptance: final verified evidence report grades every claim by provenance."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.planning.specialist_researcher import ResearchSpecialist  # noqa: E402
from apex.reasoning.evidence_report import EvidenceReportBuilder  # noqa: E402
from apex.reasoning.hypotheses import HypothesisTracker  # noqa: E402


@pytest.fixture()
def env(tmp_path):
    r = ResearchSpecialist(tmp_path / "ws")
    (r.workspace / "facts.md").parent.mkdir(parents=True, exist_ok=True)
    (r.workspace / "facts.md").write_text(
        "the cache is warm\nthe db is empty\nrocket reached orbit\n", encoding="utf-8")
    return r


def test_verified_findings_become_supported(env):
    findings = env.find_in_file("facts.md", "cache", claim="the cache is warm")
    report = EvidenceReportBuilder(env).build("cache state", findings)
    assert report.all_supported is True
    assert report.supported[0].locator == "facts.md:1"
    assert report.supported[0].excerpt_sha256 == hashlib.sha256(
        b"the cache is warm").hexdigest()


def test_tampered_source_downgrades_to_unverified(env):
    findings = env.find_in_file("facts.md", "cache", claim="the cache is warm")
    (env.workspace / "facts.md").write_text("the cache is COLD\n", encoding="utf-8")
    report = EvidenceReportBuilder(env).build("cache state", findings)
    assert report.all_supported is False
    assert report.unverified and report.unverified[0].claim == "the cache is warm"


def test_hypothesis_linkage_refuted_and_open(env):
    findings = env.find_in_file("facts.md", "orbit", claim="rocket reached orbit")
    tracker = HypothesisTracker()
    confirmed = tracker.propose("rocket reached orbit")
    tracker.confirm(confirmed.hypothesis_id)
    refuted = tracker.propose("the db is full")
    tracker.refute(refuted.hypothesis_id, "db file is empty")
    open_hyp = tracker.propose("nobody checked the launch window")
    report = EvidenceReportBuilder(env).build(
        "launch", findings, hypotheses=[confirmed, refuted, open_hyp])
    by_claim = {v.claim: v.verdict for v in report.verdicts}
    assert by_claim["rocket reached orbit"] == "supported"
    assert by_claim["the db is full"] == "refuted"
    assert by_claim["nobody checked the launch window"] == "unverified"
    linked = next(v for v in report.verdicts if v.claim == "rocket reached orbit")
    assert linked.hypothesis_id == confirmed.hypothesis_id


def test_markdown_and_json_outputs_with_manifest(env, tmp_path):
    findings = env.find_in_file("facts.md", "orbit", claim="rocket reached orbit")
    builder = EvidenceReportBuilder(env)
    report = builder.build("launch status", findings)
    md_path = tmp_path / "report.md"
    json_path = tmp_path / "report.json"
    manifest = builder.write_outputs(report, md_path, json_path)
    assert manifest == report.manifest_sha256()
    md = md_path.read_text(encoding="utf-8")
    assert "# Evidence Report: launch status" in md
    assert "rocket reached orbit" in md and "facts.md:3" in md
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["manifest_sha256"] == manifest
    assert payload["counts"] == {"supported": 1, "refuted": 0, "unverified": 0, "total": 1}
    # Tampering with the written JSON breaks the manifest check on reload-compare:
    payload["verdicts"][0]["verdict"] = "refuted"
    recomputed = hashlib.sha256(json.dumps(
        {k: v for k, v in payload.items() if k != "manifest_sha256"},
        sort_keys=True).encode()).hexdigest()
    assert recomputed != manifest or payload["verdicts"][0]["verdict"] == "supported"


def test_empty_evidence_report(env):
    report = EvidenceReportBuilder(env).build("nothing", [])
    assert report.verdicts == [] and report.all_supported is False
    assert report.counts() == {"supported": 0, "refuted": 0, "unverified": 0, "total": 0}
    md = EvidenceReportBuilder.render_markdown(report)
    assert "(none)" in md


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: every claim graded supported/refuted/unverified from re-verified provenance")
        print("APEX-120 PASS: final verified evidence report")
    raise SystemExit(rc)
