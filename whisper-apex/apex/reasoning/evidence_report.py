"""APEX-120: final verified evidence report.

Assembles research findings (APEX-093 provenance) and tracked hypotheses
(APEX-116) into a final evidence report in which every claim is graded:

* ``supported`` — its finding re-verifies against the live source
  (excerpt hash matches right now), optionally corroborated by a
  confirmed hypothesis with the same statement.
* ``refuted`` — a matching hypothesis stands refuted, regardless of
  finding state.
* ``unverified`` — no finding, a failed re-verification (tampered or
  vanished source), or only an open hypothesis. Unverified is never
  silently upgraded.

The report renders to deterministic Markdown and JSON; the JSON carries a
manifest SHA-256 over its canonical content so any later edit to the
report itself is detectable. Writing is atomic (temp + replace).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from apex.contracts import utc_now
from apex.reasoning.hypotheses import Hypothesis
from apex.planning.specialist_researcher import Finding, ResearchSpecialist


@dataclass
class ClaimVerdict:
    claim: str
    verdict: str  # supported | refuted | unverified
    locator: str = ""
    excerpt_sha256: str = ""
    hypothesis_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


@dataclass
class EvidenceReport:
    query: str
    verdicts: list[ClaimVerdict] = field(default_factory=list)
    generated_at: str = ""

    @property
    def supported(self) -> list[ClaimVerdict]:
        return [v for v in self.verdicts if v.verdict == "supported"]

    @property
    def refuted(self) -> list[ClaimVerdict]:
        return [v for v in self.verdicts if v.verdict == "refuted"]

    @property
    def unverified(self) -> list[ClaimVerdict]:
        return [v for v in self.verdicts if v.verdict == "unverified"]

    @property
    def all_supported(self) -> bool:
        return bool(self.verdicts) and len(self.supported) == len(self.verdicts)

    def counts(self) -> dict[str, int]:
        return {"supported": len(self.supported), "refuted": len(self.refuted),
                "unverified": len(self.unverified), "total": len(self.verdicts)}

    def to_dict(self) -> dict[str, Any]:
        return {"query": self.query, "generated_at": self.generated_at,
                "counts": self.counts(),
                "verdicts": [v.to_dict() for v in self.verdicts]}

    def manifest_sha256(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class EvidenceReportBuilder:
    def __init__(self, researcher: ResearchSpecialist):
        self.researcher = researcher

    def build(self, query: str, findings: Iterable[Finding],
              hypotheses: Iterable[Hypothesis] = ()) -> EvidenceReport:
        finding_list = list(findings)
        hyp_by_statement = {h.statement: h for h in hypotheses}
        verdicts: list[ClaimVerdict] = []
        seen_claims: set[str] = set()
        for finding in finding_list:
            claim_text = finding.claim
            hyp = hyp_by_statement.get(claim_text)
            verified = self.researcher.verify_finding(finding)
            if hyp is not None and hyp.status == "refuted":
                verdict = "refuted"
            elif verified:
                verdict = "supported"
            else:
                verdict = "unverified"
            verdicts.append(ClaimVerdict(
                claim=claim_text, verdict=verdict, locator=finding.locator,
                excerpt_sha256=finding.excerpt_sha256,
                hypothesis_id=hyp.hypothesis_id if hyp else None))
            seen_claims.add(claim_text)
        # Hypotheses with no finding are reported unverified (or refuted).
        for hyp in hypotheses:
            if hyp.statement not in seen_claims:
                verdict = "refuted" if hyp.status == "refuted" else "unverified"
                verdicts.append(ClaimVerdict(
                    claim=hyp.statement, verdict=verdict, locator="",
                    excerpt_sha256="", hypothesis_id=hyp.hypothesis_id))
        return EvidenceReport(query=query, verdicts=verdicts, generated_at=utc_now())

    # -- rendering ---------------------------------------------------------------
    @staticmethod
    def render_markdown(report: EvidenceReport) -> str:
        counts = report.counts()
        lines = [
            f"# Evidence Report: {report.query}",
            "",
            f"Generated: {report.generated_at}",
            f"Supported: {counts['supported']} · Refuted: {counts['refuted']} · "
            f"Unverified: {counts['unverified']} · Total: {counts['total']}",
            "",
        ]
        for title, group in (("Supported", report.supported),
                             ("Refuted", report.refuted),
                             ("Unverified", report.unverified)):
            lines.append(f"## {title}")
            if not group:
                lines.append("- (none)")
            for v in group:
                loc = v.locator or "(no provenance)"
                lines.append(f"- **{v.claim}** — `{loc}` sha256:{v.excerpt_sha256[:12] or '—'}")
            lines.append("")
        return "\n".join(lines)

    def write_outputs(self, report: EvidenceReport, md_path: str | Path,
                      json_path: str | Path) -> str:
        """Write Markdown + JSON reports atomically; return manifest SHA-256."""
        payload = report.to_dict()
        payload["manifest_sha256"] = report.manifest_sha256()
        for target, content in ((Path(md_path), self.render_markdown(report)),
                                (Path(json_path), json.dumps(payload, indent=2, sort_keys=True))):
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".evidence-", dir=str(target.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(content)
                os.replace(tmp_name, target)
            finally:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
        return payload["manifest_sha256"]
