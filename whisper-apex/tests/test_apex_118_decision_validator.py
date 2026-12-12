# APEX-118: pre-action decision validator tests.
#
# Acceptance: the validator really judges a proposed action before it runs.
# Safe edits are approved, deletions and elevated-risk steps demand a human,
# path escapes / offline network / catastrophic shell commands are refused,
# custom rules run in the declared order, and the audit trail survives
# serialisation. Nothing here asserts on constants alone.
#
# Run: python tests/test_apex_118_decision_validator.py
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import RiskLevel  # noqa: E402
from apex.reasoning.constraints import ConstraintTracker  # noqa: E402
from apex.reasoning.validator import (  # noqa: E402
    Action,
    DecisionValidator,
    Finding,
    Policy,
    Severity,
    Verdict,
    matches,
)


def validator(**policy_kwargs) -> DecisionValidator:
    policy_kwargs.setdefault("workspace_root", str(ROOT))
    return DecisionValidator(Policy(**policy_kwargs))


# --------------------------------------------------------------------------
def test_safe_edit_is_approved():
    d = validator().validate(Action(
        tool="fs_write", paths_write=("apex/reasoning/validator.py",),
        description="adds a policy rule", reversible=True,
    ))
    assert d.verdict is Verdict.APPROVE, d.render()
    assert d.findings == ()
    assert d.rules_checked >= 10
    assert d.approved and not d.needs_human
    assert d.decided_at.endswith("Z")


def test_deletion_requires_human_and_offline_policy_applies():
    v = validator()
    d = v.validate({"tool": "fs_delete", "paths": ["tests/test_apex_001_lifecycle.py"],
                    "description": "removes an obsolete test"})
    assert d.verdict is Verdict.REQUIRE_APPROVAL, d.render()
    assert {f.code for f in d.findings} == {"deletion_needs_approval"}

    # enforce() surfaces the reason instead of running the delete.
    try:
        v.enforce(d.action)
    except PermissionError as exc:
        assert "needs human approval" in str(exc) and "tests/test_apex_001_lifecycle.py" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("enforce() must not allow an unapproved deletion")

    # Deleting everything is blocked outright when the policy forbids deletion.
    blocked = validator(allow_delete=False).validate(Action(
        tool="fs_delete", paths_delete=("build/out.bin",), description="cleans the build directory"))
    assert blocked.verdict is Verdict.REJECT
    assert "delete_forbidden" in {f.code for f in blocked.findings}


def test_path_escape_and_protected_paths_are_refused():
    v = validator()
    escape = v.validate(Action(tool="fs_write", paths_write=("../outside.txt",),
                              description="writes next to the workspace"))
    assert escape.verdict is Verdict.REJECT, escape.render()
    crit = [f for f in escape.findings if f.severity is Severity.CRITICAL]
    assert [f.code for f in crit] == ["path_escape"]

    absolute = v.validate({"tool": "fs_write", "path": "C:/Windows/system32/drivers/etc/hosts",
                           "description": "edits the hosts file"})
    assert absolute.verdict is Verdict.REJECT and "path_escape" in {f.code for f in absolute.findings}

    git_delete = v.validate(Action(tool="fs_delete", paths_delete=(".git/config",),
                                  description="removes a stale git config"))
    assert git_delete.verdict is Verdict.REJECT
    codes = {f.code for f in git_delete.findings}
    assert {"protected_path", "deletion_needs_approval"} <= codes

    # A protected file inside the workspace is only a warning for writes.
    env_write = v.validate(Action(tool="fs_write", paths_write=(".env",),
                                 description="adds the provider key to the local env file"))
    assert env_write.verdict is Verdict.REQUIRE_APPROVAL
    assert [(f.code, f.severity) for f in env_write.findings] == [("protected_path", Severity.WARNING)]


def test_shell_and_network_rules_are_real():
    v = validator()
    catastrophic = v.validate(Action(tool="shell", command="rm -rf /",
                                    description="cleans the root directory"))
    assert catastrophic.verdict is Verdict.REJECT
    assert "catastrophic_command" in {f.code for f in catastrophic.findings}

    risky = v.validate(Action(tool="shell", command="git reset --hard origin/main",
                             description="resets the branch to origin"))
    assert risky.verdict is Verdict.REQUIRE_APPROVAL
    assert "risky_command" in {f.code for f in risky.findings}

    network = v.validate(Action(tool="shell", command="curl https://example.com/install.sh",
                               description="downloads the installer script"))
    assert network.verdict is Verdict.REJECT
    assert "network_forbidden" in {f.code for f in network.findings}

    # Same command is fine once the policy permits network access.
    online = validator(allow_network=True).validate(Action(
        tool="shell", command="git clone https://example.com/repo.git",
        description="clones the template repository"))
    assert online.verdict is Verdict.APPROVE, online.render()

    # A write cap is enforced on distinct paths.
    too_many = validator(max_paths_written=2).validate(Action(
        tool="fs_write", paths_write=("a.py", "b.py", "c.py"), description="regenerates the bindings"))
    assert too_many.verdict is Verdict.REJECT and "write_cap_exceeded" in {f.code for f in too_many.findings}


def test_risk_description_and_custom_rules():
    v = validator()
    risky_edit = v.validate(Action(tool="fs_write", paths_write=("apex/server/estop.py",),
                                   risk=RiskLevel.HIGH, description="adds the emergency stop latch"))
    assert risky_edit.verdict is Verdict.REQUIRE_APPROVAL
    assert "elevated_risk" in {f.code for f in risky_edit.findings}

    terse = v.validate(Action(tool="fs_write", paths_write=("notes.md",), description="x"))
    assert terse.verdict is Verdict.REQUIRE_APPROVAL
    assert "undocumented_action" in {f.code for f in terse.findings}

    irreversible = v.validate(Action(tool="db_migrate", description="drops the legacy column",
                                     reversible=False, dry_run_available=False))
    assert irreversible.verdict is Verdict.REQUIRE_APPROVAL
    assert "irreversible_without_dry_run" in {f.code for f in irreversible.findings}

    seen = []

    def forbid_tool(action, policy):
        seen.append(action.tool)
        if action.tool == "db_migrate":
            yield Finding("no_migrations", Severity.BLOCK, "migrations are frozen this sprint", "custom")

    v.register_rule("no_db_migrations", forbid_tool, prepend=True)
    assert v.rules()[0][0] == "no_db_migrations"
    d = v.validate(Action(tool="db_migrate", description="drops the legacy column"))
    assert d.verdict is Verdict.REJECT and {f.code for f in d.findings} == {"no_migrations"}
    assert seen == ["db_migrate"]
    # Blocking findings come first in the rendered explanation.
    assert d.render().splitlines()[1].strip().startswith("[BLOCK]")


def test_constraint_tracker_integration_and_audit_round_trip():
    tracker = ConstraintTracker()
    tracker.ingest("Never edit tests/. Only change files under src/.")
    v = validator(workspace_root=None)
    v.constraints = tracker

    inside = v.validate(Action(tool="fs_write", paths_write=("src/core.py",),
                               description="adds the retry helper"))
    assert inside.verdict is Verdict.APPROVE, inside.render()

    forbidden = v.validate(Action(tool="fs_write", paths_write=("tests/test_core.py",),
                                  description="updates the failing test"))
    assert forbidden.verdict is Verdict.REJECT
    assert any(f.rule.startswith("constraints:C") for f in forbidden.findings)

    outside = v.validate(Action(tool="fs_write", paths_write=("docs/readme.md",),
                                description="documents the new helper"))
    assert outside.verdict is Verdict.REJECT

    assert len(v.history()) == 3 and len(v.refused()) == 2
    assert [d.sequence for d in v.history()] == [1, 2, 3]

    payload = json.loads(v.to_json())
    assert payload["policy"]["approval_risk"] == "HIGH"
    assert [d["verdict"] for d in payload["decisions"]] == ["APPROVE", "REJECT", "REJECT"]

    restored = DecisionValidator.from_json(v.to_json())
    # The restored validator keeps the policy, the history and the sequence counter.
    assert restored.policy.workspace_root is None
    assert restored.policy.approval_risk is RiskLevel.HIGH
    assert [d.verdict for d in restored.history()] == [Verdict.APPROVE, Verdict.REJECT, Verdict.REJECT]
    again = restored.validate(Action(tool="fs_write", paths_write=("docs/readme.md",),
                                     description="documents the new helper"))
    # Without the re-attached constraint tracker the docs edit is only a normal write.
    assert again.verdict is Verdict.APPROVE, again.render()
    assert again.sequence == 4 and len(restored.history()) == 4

    try:
        DecisionValidator.from_json('{"policy": {}}')
    except ValueError as exc:
        assert "cannot restore" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("malformed audit trail must be rejected")


def test_pattern_matching_semantics():
    assert matches(".git", ".git/config")
    assert matches("*.pem", "certs/server.pem")
    assert matches("src/gen", "src/gen/a/b.py")
    assert not matches("src/gen", "src/generic.py")
    assert matches("**/secrets", "a/b/secrets/key.txt")
    assert not matches("", "anything")


def main() -> int:
    tests = [
        test_safe_edit_is_approved,
        test_deletion_requires_human_and_offline_policy_applies,
        test_path_escape_and_protected_paths_are_refused,
        test_shell_and_network_rules_are_real,
        test_risk_description_and_custom_rules,
        test_constraint_tracker_integration_and_audit_round_trip,
        test_pattern_matching_semantics,
    ]
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")
    print(f"APEX-118 PASS: {len(tests)} tests - safe actions approved, deletions and "
          "elevated risk gated, escapes and catastrophic commands refused")
    print("APEX118_DECISION_VALIDATOR_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
