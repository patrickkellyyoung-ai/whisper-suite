# APEX-095: independent verification specialist + Wave 1 hard gate.
#
# Acceptance: give APEX a real broken repository, then inspect -> patch ->
# build -> test -> verify, and prove that
#   * the builder cannot self-approve (a distinct approver is required),
#   * the repository genuinely failed before the repair and genuinely
#     passes after it (baseline run, clean-room rerun on a byte-identical
#     copy, no test tampering), and
#   * approval is void if the verified bytes change afterwards.
#
# Everything runs against real subprocesses: pytest collects and executes
# the fixture suite, compileall performs the build, and the patch is
# applied with the APEX-056 patch engine.
#
# Run: python tests/test_apex_095_wave1_gate.py
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.patch_engine import PatchError, apply_patch, parse_unified_diff  # noqa: E402
from apex.coding.repo_scan import scan_repository  # noqa: E402
from apex.coding.syntax_check import validate_tree  # noqa: E402
from apex.coding.test_runner import run_pytest  # noqa: E402

# --------------------------------------------------------------------------
# The broken repository: `average` subtracts one, so two of three tests
# fail. The bug is a real arithmetic defect, not a missing import.
BROKEN_FILES = {
    "pyproject.toml": (
        "[project]\n"
        'name = "calcgate"\n'
        'version = "0.1.0"\n'
        'requires-python = ">=3.10"\n'
    ),
    "calcgate/__init__.py": "from .stats import average\n",
    "calcgate/stats.py": (
        "def average(values):\n"
        '    """Arithmetic mean of a non-empty sequence."""\n'
        "    total = sum(values)\n"
        "    return total / len(values) - 1\n"
    ),
    "tests/test_stats.py": (
        "import pytest\n"
        "from calcgate.stats import average\n"
        "\n"
        "def test_average_simple():\n"
        "    assert average([2, 4, 6]) == 4.0\n"
        "\n"
        "def test_average_single():\n"
        "    assert average([7]) == 7.0\n"
        "\n"
        "def test_average_float():\n"
        "    assert average([1.5, 2.5]) == 2.0\n"
        "\n"
        "def test_average_empty_raises():\n"
        "    with pytest.raises(ZeroDivisionError):\n"
        "        average([])\n"
    ),
}

FIX_DIFF = "\n".join([
    "--- a/calcgate/stats.py",
    "+++ b/calcgate/stats.py",
    "@@ -1,4 +1,4 @@",
    " def average(values):",
    '     """Arithmetic mean of a non-empty sequence."""',
    "     total = sum(values)",
    "-    return total / len(values) - 1",
    "+    return total / len(values)",
    "",
])

NOOP_DIFF = "\n".join([
    "--- a/calcgate/stats.py",
    "+++ b/calcgate/stats.py",
    "@@ -1,1 +1,2 @@",
    " def average(values):",
    "+# looked fine to the builder",
    "",
])

TAMPER_DIFF = "\n".join([
    "--- a/tests/test_stats.py",
    "+++ b/tests/test_stats.py",
    "@@ -4,2 +4,2 @@",
    " def test_average_simple():",
    "-    assert average([2, 4, 6]) == 4.0",
    "+    assert average([2, 4, 6]) == 3.0",
    "",
])


class SelfApprovalRejected(Exception):
    """Raised when the builder tries to approve its own work."""

    def __init__(self, actor: str):
        super().__init__(f"builder {actor!r} cannot approve its own patch")
        self.actor = actor


class VerificationError(Exception):
    """Raised when a run cannot even be attempted (policy violation)."""


@dataclass
class Verdict:
    approved: bool
    reason: str
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"approved": self.approved, "reason": self.reason, "evidence": self.evidence}


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="")


class IndependentVerifier:
    """Evidence-based gate: only a distinct actor may approve a real fix."""

    BUILD_TIMEOUT = 120

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.evidence: dict | None = None

    def snapshot(self) -> dict[str, str]:
        hashes = {}
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            parts = set(path.parts)
            if "__pycache__" in parts or path.suffix in (".pyc", ".pyo"):
                continue
            hashes[path.relative_to(self.root).as_posix()] = sha_file(path)
        return hashes

    def run_suite(self, root: Path | None = None):
        target = Path(root or self.root)
        return run_pytest(target, ["tests"],
                          extra_args=["-p", "no:cacheprovider", "-o", "addopts="])

    def build(self) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "compileall", "-q", "calcgate"],
            cwd=str(self.root), capture_output=True, text=True, timeout=self.BUILD_TIMEOUT)

    def inspect(self) -> dict:
        inventory = scan_repository(self.root)
        syntax = validate_tree(self.root, include_rust=False)
        baseline = self.run_suite()
        return {
            "files": len(inventory.files),
            "languages": sorted(inventory.languages),
            "syntax_ok": all(r.ok for r in syntax),
            "baseline_ok": baseline.ok,
            "baseline_report": baseline.to_dict(),
            "failing": [c.name for c in baseline.cases if c.status in ("failed", "error")],
        }

    def clean_room_suite(self, expected_hashes: dict[str, str]):
        """Re-run the suite on a byte-identical copy, outside the worktree."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            copy = Path(td) / "repo"
            shutil.copytree(self.root, copy,
                            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
            mismatched = [
                rel for rel, digest in expected_hashes.items()
                if not (copy / rel).is_file() or sha_file(copy / rel) != digest
            ]
            if mismatched:
                return None, f"clean-room copy differs from verified bytes: {mismatched}"
            report = self.run_suite(copy)
            return report, None

    def verify(self, diff_text: str, *, builder: str, approver: str) -> Verdict:
        if not approver or not approver.strip():
            raise VerificationError("an approval needs a named verifier")
        if approver.strip().casefold() == builder.strip().casefold():
            raise SelfApprovalRejected(approver.strip())

        before = self.snapshot()
        touched = {patch.target for patch in parse_unified_diff(diff_text)}
        tampered = sorted(p for p in touched if p == "tests" or p.startswith("tests/"))
        if tampered:
            return Verdict(False, f"fix modifies test files: {tampered}",
                           {"touched": sorted(touched)})

        baseline = self.run_suite()
        if baseline.ok:
            return Verdict(False, "repository is not broken: baseline suite already passes",
                           {"baseline": baseline.to_dict()})
        if baseline.exit_code not in (1, 2):
            return Verdict(False, f"baseline suite did not run cleanly (exit {baseline.exit_code})",
                           {"baseline": baseline.to_dict()})

        apply_patch(self.root, diff_text)  # raises PatchError on stale context
        build = self.build()
        after = self.run_suite()
        evidence = {
            "builder": builder,
            "approver": approver,
            "baseline_counts": baseline.counts,
            "baseline_failing": [c.name for c in baseline.cases if c.status != "passed"],
            "build_returncode": build.returncode,
            "build_stderr": build.stderr[-500:],
            "verified_counts": after.counts,
            "verified_output_tail": after.output_tail[-800:],
        }
        if build.returncode != 0:
            return Verdict(False, f"build failed after patch (exit {build.returncode})", evidence)
        if not after.ok:
            return Verdict(False, "tests still failing after patch: "
                                  f"{[c.name for c in after.cases if c.status != 'passed']}",
                           evidence)

        current = self.snapshot()
        test_drift = sorted(
            rel for rel, digest in before.items()
            if (rel == "tests" or rel.startswith("tests/")) and current.get(rel) != digest)
        if test_drift:
            return Verdict(False, f"test files changed during verification: {test_drift}", evidence)
        unexpected = sorted(rel for rel in current if rel not in before)
        if unexpected:
            return Verdict(False, f"unexpected new files: {unexpected}", evidence)

        clean_report, problem = self.clean_room_suite(current)
        if problem:
            return Verdict(False, problem, evidence)
        evidence["clean_room_counts"] = clean_report.counts
        evidence["clean_room_ok"] = clean_report.ok
        if not clean_report.ok:
            return Verdict(False, "clean-room rerun failed; the fix is not reproducible", evidence)

        evidence["files"] = current
        evidence["changed"] = sorted(
            rel for rel, digest in current.items() if before.get(rel) != digest)
        self.evidence = evidence
        return Verdict(True, f"independent verification by {approver.strip()} passed", evidence)

    def recheck(self) -> Verdict:
        """Confirm the approved bytes are still what runs."""
        if not self.evidence:
            raise VerificationError("nothing has been verified yet")
        live = self.snapshot()
        stale = sorted(rel for rel, digest in self.evidence["files"].items()
                       if live.get(rel) != digest)
        if stale:
            return Verdict(False, f"workspace changed after verification: {stale}")
        report = self.run_suite()
        if not report.ok:
            return Verdict(False, "verified suite no longer passes")
        return Verdict(True, "verified bytes unchanged and suite still green",
                       {"counts": report.counts})


def broken_repo(root: Path) -> None:
    write_tree(root, BROKEN_FILES)


# --------------------------------------------------------------------------
def test_broken_repo_really_fails_and_is_inspectable():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        broken_repo(root)
        verifier = IndependentVerifier(root)
        report = verifier.inspect()
        assert report["files"] == 4, report["files"]
        assert "Python" in report["languages"] and "TOML" in report["languages"]
        assert report["syntax_ok"] is True
        assert report["baseline_ok"] is False
        assert report["baseline_report"]["counts"] == {
            "passed": 1, "failed": 3, "skipped": 0, "error": 0, "total": 4}, \
            report["baseline_report"]["counts"]
        assert verifier.build().returncode == 0, "broken repo must still build"


def test_full_pipeline_fixes_broken_repo_and_is_independently_approved():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        broken_repo(root)
        before = {rel: sha_file(root / rel) for rel in BROKEN_FILES}
        verifier = IndependentVerifier(root)
        verdict = verifier.verify(FIX_DIFF, builder="Coder", approver="Verifier")
        assert verdict.approved is True, verdict.to_dict()
        assert verdict.evidence["changed"] == ["calcgate/stats.py"], verdict.evidence["changed"]
        assert verdict.evidence["baseline_counts"]["failed"] == 3
        assert verdict.evidence["verified_counts"] == {
            "passed": 4, "failed": 0, "skipped": 0, "error": 0, "total": 4}, \
            verdict.evidence["verified_counts"]
        assert verdict.evidence["clean_room_ok"] is True

        # The suite outcome is real: the bug is gone.
        assert "total / len(values) - 1" not in (root / "calcgate/stats.py").read_text()
        # Tests are byte-identical to the pre-verification snapshot.
        for rel in BROKEN_FILES:
            if rel.startswith("tests/"):
                assert sha_file(root / rel) == before[rel], rel
        # And the gate re-checks the approved bytes.
        assert verifier.recheck().approved is True


def test_builder_cannot_self_approve():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        broken_repo(root)
        verifier = IndependentVerifier(root)
        for alias in ("Coder", "coder", "  CoDeR  "):
            try:
                verifier.verify(FIX_DIFF, builder="Coder", approver=alias)
            except SelfApprovalRejected as exc:
                assert exc.actor.casefold() == "coder"
            else:
                raise AssertionError(f"self-approval by {alias!r} was accepted")
        for blank in ("", "   "):
            try:
                verifier.verify(FIX_DIFF, builder="Coder", approver=blank)
            except VerificationError:
                pass
            else:
                raise AssertionError("an unnamed approver was accepted")
        # Refusals must not have modified anything.
        assert (root / "calcgate/stats.py").read_text() == BROKEN_FILES["calcgate/stats.py"]
        assert verifier.evidence is None


def test_gate_rejects_test_tampering():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        broken_repo(root)
        before = sha_file(root / "tests/test_stats.py")
        verdict = IndependentVerifier(root).verify(TAMPER_DIFF, builder="Coder", approver="Verifier")
        assert verdict.approved is False
        assert "test files" in verdict.reason, verdict.reason
        assert sha_file(root / "tests/test_stats.py") == before


def test_gate_rejects_a_fake_fix():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        broken_repo(root)
        verifier = IndependentVerifier(root)
        verdict = verifier.verify(NOOP_DIFF, builder="Coder", approver="Verifier")
        assert verdict.approved is False
        assert "still failing" in verdict.reason, verdict.reason
        assert verdict.evidence["build_returncode"] == 0
        assert verdict.evidence["verified_counts"]["failed"] == 3
        assert verifier.evidence is None


def test_gate_rejects_unbroken_repo():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        broken_repo(root)
        IndependentVerifier(root).verify(FIX_DIFF, builder="Coder", approver="Verifier")
        # A second run finds nothing to fix; it must not rubber-stamp.
        verdict = IndependentVerifier(root).verify(FIX_DIFF, builder="Coder", approver="Verifier")
        assert verdict.approved is False
        assert "not broken" in verdict.reason, verdict.reason


def test_evidence_is_void_after_further_edits():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        broken_repo(root)
        verifier = IndependentVerifier(root)
        assert verifier.verify(FIX_DIFF, builder="Coder", approver="Verifier").approved
        stats = root / "calcgate/stats.py"
        original = stats.read_bytes()
        stats.write_bytes(original + b"# post-approval drift\n")
        stale = verifier.recheck()
        assert stale.approved is False and "changed" in stale.reason
        stats.write_bytes(original)
        assert verifier.recheck().approved is True


def test_patch_engine_rejects_a_stale_diff():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        broken_repo(root)
        stats = root / "calcgate/stats.py"
        stats.write_text(BROKEN_FILES["calcgate/stats.py"].replace("average", "mean"))
        try:
            apply_patch(root, FIX_DIFF)
        except PatchError as exc:
            assert exc.code == "CONTEXT_MISMATCH", exc.code
        else:
            raise AssertionError("stale context was applied")


test_broken_repo_really_fails_and_is_inspectable()
test_full_pipeline_fixes_broken_repo_and_is_independently_approved()
test_builder_cannot_self_approve()
test_gate_rejects_test_tampering()
test_gate_rejects_a_fake_fix()
test_gate_rejects_unbroken_repo()
test_evidence_is_void_after_further_edits()
test_patch_engine_rejects_a_stale_diff()

print("APEX-095 PASS: broken repo inspected, patched, built, tested and independently verified")
print("self-approval refused; test tampering and fake fixes rejected; approval void after drift")
print("APEX095_WAVE1_GATE_OK")
