"""WHISP-377 acceptance tests: `whisper fix` auto-diagnose and verified patch.

Every case runs the real Whisper frontend through :func:`diagnose`, and the
repairs are re-diagnosed before they may be written, so these tests assert the
parser's actual verdict -- not a stubbed one.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whisper_lang.frontend.unified_parser import parse_source  # noqa: E402
from whisper_lang.tools.ai_fix import (  # noqa: E402
    Diagnostic,
    FixOutcome,
    FixProposal,
    diagnose,
    fix_file,
    main,
    propose_fixes,
)

BROKEN = {
    "missing_brace": "fn main() {\n    return 1;\n",
    "stray_brace": "fn main() {\n    return 1;\n}\n}\n",
    "typo": "fucn main() {\n    return 1;\n}\n",
    "missing_paren": "fn main() {\n    let x = (1 + 2;\n    return x;\n}\n",
}
UNFIXABLE = "fn main() {\n    return 1 +;\n}\n"
GOOD = "fn main() {\n    return 1;\n}\n"


def write(tmp_path: Path, text: str, name: str = "sample.wh") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# ------------------------------------------------------------------ diagnosing
def test_clean_file_has_no_errors():
    assert not [d for d in diagnose(GOOD) if d.is_error]


def test_missing_brace_is_reported_with_a_real_location():
    found = diagnose(BROKEN["missing_brace"])

    assert len(found) == 1
    assert found[0].is_error
    assert found[0].code == "E-UNTERMINATED"
    assert "unterminated" in found[0].message.lower()
    assert found[0].line == 1 and found[0].col >= 1


def test_stray_brace_and_typo_are_unexpected_token_errors():
    stray = diagnose(BROKEN["stray_brace"])[0]
    typo = diagnose(BROKEN["typo"])[0]
    assert stray.code == "E-UNEXPECTED" and "unexpected token '}'" in stray.message
    assert typo.code == "E-UNEXPECTED" and "unexpected token '{'" in typo.message
    assert typo.line == 1


def test_missing_paren_is_reported_as_unbalanced():
    found = diagnose(BROKEN["missing_paren"])[0]
    assert found.code == "E-UNBALANCED"
    assert "expected ')'" in found.message
    assert found.line == 2


def test_parseable_file_reports_linter_warnings():
    source = "fn main() {\n    let unused = 1;\n    return 0;\n}\n"
    found = diagnose(source)

    assert found, "the linter runs on a file that parses"
    assert all(d.severity == "warning" and d.code.startswith("W-") for d in found)
    assert any("Unused variable" in d.message for d in found)


def test_diagnostic_serialises():
    payload = Diagnostic("E-X", "boom", 3, 7).as_dict()
    assert payload == {"code": "E-X", "message": "boom", "line": 3, "col": 7,
                       "severity": "error", "hint": ""}


# -------------------------------------------------------------------- proposals
@pytest.mark.parametrize("case", sorted(BROKEN))
def test_verified_repair_parses_clean(case):
    source = BROKEN[case]
    proposals = propose_fixes(source)

    assert proposals, f"no repair proposed for {case}"
    verified = [p for p in proposals if p.verified]
    assert verified, f"no verified repair for {case}: {[(p.kind, p.verified) for p in proposals]}"
    best = verified[0]
    parse_source(best.source)  # raises if the patch does not really work
    assert not [d for d in diagnose(best.source) if d.is_error]


def test_chain_repair_mentions_every_step():
    proposals = propose_fixes(BROKEN["stray_brace"])
    chain = [p for p in proposals if p.kind == "repair-chain"]
    assert chain and chain[0].verified
    assert "brace" in chain[0].description
    assert chain[0].original == BROKEN["stray_brace"]


def test_diff_shows_the_change():
    proposal = [p for p in propose_fixes(BROKEN["typo"]) if p.verified][0]
    diff = proposal.diff("sample.wh")
    assert diff.startswith("--- a/sample.wh")
    assert "-fucn main() {" in diff and "+fn main() {" in diff


def test_unfixable_source_yields_no_proposal():
    assert propose_fixes(UNFIXABLE) == []
    assert proposed_verified(UNFIXABLE) == []


def proposed_verified(source):
    return [p for p in propose_fixes(source) if p.verified]


def test_clean_source_has_nothing_to_propose():
    assert propose_fixes(GOOD) == []


def test_proposal_never_claims_verification_without_reparsing():
    """A hand-made proposal for a still-broken text must stay unverified."""
    broken = "fn main() {\n    return 1 +;\n}\n"
    proposal = FixProposal(
        kind="pretend",
        description="looks fixed",
        diagnostic=diagnose(broken)[0],
        source=broken.replace("1 +", "1 + 2"),
        original=broken,
    )
    assert proposal.verified is False
    assert proposal.diagnostics_after == ()


def test_ai_rewrite_is_gated_by_the_same_verification():
    prompts = []

    def ai_fn(prompt):
        prompts.append(prompt)
        return "```whisper\n" + GOOD + "```\n"

    proposals = propose_fixes(UNFIXABLE, ai_fn=ai_fn)
    ai = [p for p in proposals if p.kind == "ai-rewrite"]
    assert ai and ai[0].verified
    assert ai[0].source == GOOD
    assert "1 +;" in prompts[0] and "unexpected token" in prompts[0]


def test_ai_hallucination_is_reported_unverified():
    def bad_ai(prompt):
        return BROKEN["stray_brace"] + "    return 1 +;\n"

    proposals = propose_fixes(UNFIXABLE, ai_fn=bad_ai)
    ai = [p for p in proposals if p.kind == "ai-rewrite"]
    assert ai and ai[0].verified is False


def test_ai_failure_does_not_break_the_tool():
    def exploding(prompt):
        raise RuntimeError("provider down")

    assert [p for p in propose_fixes(UNFIXABLE, ai_fn=exploding) if p.kind == "ai-rewrite"] == []
    assert [p for p in propose_fixes(UNFIXABLE, ai_fn=lambda p: "") if p.kind == "ai-rewrite"] == []


# ---------------------------------------------------------------------- files
def test_dry_run_writes_nothing(tmp_path):
    path = write(tmp_path, BROKEN["typo"])
    outcome = fix_file(path)

    assert isinstance(outcome, FixOutcome)
    assert outcome.error_count == 1
    assert outcome.applied is None and outcome.after is None
    assert path.read_text(encoding="utf-8") == BROKEN["typo"]
    assert not path.with_suffix(".wh.bak").exists()
    assert outcome.diff().startswith("--- a/sample.wh")


def test_apply_writes_the_verified_patch_and_keeps_a_backup(tmp_path):
    path = write(tmp_path, BROKEN["missing_brace"])
    outcome = fix_file(path, apply=True)

    assert outcome.applied is not None and outcome.applied.verified
    assert parse_source(path.read_text(encoding="utf-8"))
    assert path.with_suffix(".wh.bak").read_text(encoding="utf-8") == BROKEN["missing_brace"]
    assert outcome.verified


def test_apply_refuses_unverified_patches(tmp_path):
    path = write(tmp_path, UNFIXABLE)
    outcome = fix_file(path, apply=True)

    assert outcome.applied is None
    assert path.read_text(encoding="utf-8") == UNFIXABLE
    assert not path.with_suffix(".wh.bak").exists()


def test_apply_can_skip_the_backup(tmp_path):
    path = write(tmp_path, BROKEN["stray_brace"])
    outcome = fix_file(path, apply=True, backup=False)

    assert outcome.applied is not None
    assert not path.with_suffix(".wh.bak").exists()
    assert parse_source(path.read_text(encoding="utf-8"))


def test_missing_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="File not found"):
        fix_file(tmp_path / "nope.wh")


def test_clean_file_reports_clean(tmp_path):
    path = write(tmp_path, GOOD)
    outcome = fix_file(path, apply=True)
    assert outcome.clean and outcome.proposals == () and outcome.applied is None


# ------------------------------------------------------------------------ CLI
def test_cli_reports_and_returns_success_for_a_fixable_file(tmp_path, capsys):
    path = write(tmp_path, BROKEN["typo"])

    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "whisper fix" in out and "patch 1" in out and "verified" in out
    assert "dry run" in out
    assert path.read_text(encoding="utf-8") == BROKEN["typo"], "without --write nothing changes"


def test_cli_write_applies_the_patch(tmp_path, capsys):
    path = write(tmp_path, BROKEN["missing_paren"])

    assert main([str(path), "--write"]) == 0
    assert "applied:" in capsys.readouterr().out
    assert parse_source(path.read_text(encoding="utf-8"))


def test_cli_fails_on_an_unfixable_file(tmp_path, capsys):
    path = write(tmp_path, UNFIXABLE)

    assert main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "no automatic repair matched" in out


def test_cli_json_report_is_machine_readable(tmp_path, capsys):
    path = write(tmp_path, BROKEN["stray_brace"])

    assert main([str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["path"] == str(path)
    assert payload["error_count"] == 1
    assert payload["diagnostics"][0]["code"] == "E-UNEXPECTED"
    assert payload["proposals"][0]["verified"] is True
    assert payload["applied"] is None


if __name__ == "__main__":
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-377 PASS")
    raise SystemExit(code)
