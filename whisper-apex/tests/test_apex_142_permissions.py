"""APEX-142 acceptance tests: per-agent permission editor (ui/js/permissions.js).

The security rules are asserted against the real module executed under Node:
deny-wins, specificity, unknown-capability refusal, approval gating and the
lockout guard.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "ui" / "js" / "permissions.js"


def run_node(script: str, timeout: float = 60.0) -> str:
    source = f'import * as P from {json.dumps(MODULE.as_uri())};\n' + script
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", source],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"node exited {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.stdout.strip()


def test_pattern_matching_covers_exact_and_wildcard():
    out = run_node(
        """
console.log(JSON.stringify({
  exact: P.patternMatches("fs.read", "fs.read"),
  prefix: P.patternMatches("fs.*", "fs.write"),
  noWildcard: P.patternMatches("fs.read", "fs.write"),
  wrongPrefix: P.patternMatches("fs.*", "terminal.exec"),
  empty: P.patternMatches("", "fs.read"),
}));
"""
    )
    data = json.loads(out)
    assert data == {"exact": True, "prefix": True, "noWildcard": False,
                    "wrongPrefix": False, "empty": False}


def test_deny_beats_a_broader_grant():
    out = run_node(
        """
const ed = new P.PermissionEditor({ allow: ["fs.*"], deny: ["fs.delete"] });
console.log(JSON.stringify({
  read: ed.effective("fs.read"), del: ed.effective("fs.delete"),
  exec: ed.effective("terminal.exec"),
}));
"""
    )
    data = json.loads(out)
    assert data["read"]["allowed"] is True
    assert data["read"]["reason"] == "granted by fs.*"
    assert data["del"]["allowed"] is False
    assert data["del"]["reason"] == "denied by fs.delete"
    assert data["exec"]["allowed"] is False
    assert data["exec"]["reason"] == "not granted"


def test_exact_grant_wins_over_wildcard_regardless_of_order():
    out = run_node(
        """
const a = new P.PermissionEditor({ allow: ["fs.*", "terminal.exec"] });
const b = new P.PermissionEditor({ allow: ["terminal.exec", "fs.*"] });
a.set("terminal.exec", "allow", { actor: "kelly", approved: true });
console.log(JSON.stringify({ a: a.list(), b: b.list() }));
"""
    )
    data = json.loads(out)
    for root in ("a", "b"):
        rows = {row["cap"]: row for row in data[root]}
        assert rows["terminal.exec"]["allowed"] is True
        assert rows["fs.write"]["allowed"] is True
        assert rows["desktop.control"]["allowed"] is False


def test_unknown_capability_is_refused_at_construction_and_edit():
    out = run_node(
        """
let constructed = null;
let edited = null;
try { new P.PermissionEditor({ allow: ["fs.telepathy"] }); }
catch (e) { constructed = { code: e.code, name: e.name }; }
const ed = new P.PermissionEditor({ allow: ["fs.read"] });
try { ed.set("root.everything", "allow", { actor: "kelly" }); }
catch (e) { edited = { code: e.code, message: e.message }; }
console.log(JSON.stringify({ constructed, edited, unknown: ed.effective("nope.thing") }));
"""
    )
    data = json.loads(out)
    assert data["constructed"] == {"code": "UNKNOWN_CAPABILITY", "name": "PermissionError"}
    assert data["edited"]["code"] == "UNKNOWN_CAPABILITY"
    assert data["unknown"] == {"cap": "nope.thing", "allowed": False,
                               "reason": "unknown capability"}


def test_bad_mode_and_missing_actor_are_rejected():
    out = run_node(
        """
const ed = new P.PermissionEditor({ allow: [] });
const results = {};
for (const [label, fn] of Object.entries({
  mode: () => ed.set("fs.read", "maybe", { actor: "kelly" }),
  actor: () => ed.set("fs.read", "allow", { actor: "   " }),
})) {
  try { fn(); results[label] = "applied"; }
  catch (e) { results[label] = e.code; }
}
console.log(JSON.stringify(results));
"""
    )
    data = json.loads(out)
    assert data == {"mode": "BAD_MODE", "actor": "NO_ACTOR"}


def test_high_and_critical_capabilities_require_approval():
    out = run_node(
        """
const ed = new P.PermissionEditor({ allow: [] });
const results = {};
try { ed.grant("fs.delete", { actor: "kelly" }); results.fsDelete = "applied"; }
catch (e) { results.fsDelete = e.code; }
results.blockedAfter = ed.effective("fs.delete").allowed;
try { ed.grant("terminal.exec", { actor: "kelly", approved: true }); results.approved = "applied"; }
catch (e) { results.approved = e.code; }
results.execAfter = ed.effective("terminal.exec").allowed;
try { ed.grant("fs.write", { actor: "kelly" }); results.medium = "applied"; }
catch (e) { results.medium = e.code; }
console.log(JSON.stringify(results));
"""
    )
    data = json.loads(out)
    assert data["fsDelete"] == "APPROVAL_REQUIRED"
    assert data["blockedAfter"] is False, "a refused grant must not partially apply"
    assert data["approved"] == "applied"
    assert data["execAfter"] is True
    assert data["medium"] == "applied", "MEDIUM risk needs no approval"


def test_revoking_own_permission_edit_is_a_lockout_guard():
    out = run_node(
        """
const ed = new P.PermissionEditor({ allow: ["permissions.edit"] });
const results = {};
try { ed.revoke("permissions.edit", { actor: "kelly" }); results.revoke = "applied"; }
catch (e) { results.revoke = e.code; }
results.after = ed.effective("permissions.edit").allowed;
try { ed.revoke("permissions.*", { actor: "kelly" }); results.wildcard = "applied"; }
catch (e) { results.wildcard = e.code; }
try {
  const change = ed.revoke("permissions.edit", { actor: "kelly", approved: true });
  results.approved = change.mode;
} catch (e) { results.approved = e.code; }
results.finalState = ed.effective("permissions.edit").allowed;
console.log(JSON.stringify(results));
"""
    )
    data = json.loads(out)
    assert data["revoke"] == "APPROVAL_REQUIRED"
    assert data["after"] is True
    assert data["wildcard"] == "APPROVAL_REQUIRED"
    assert data["approved"] == "deny"
    assert data["finalState"] is False


def test_set_reports_before_and_after_with_the_actor():
    out = run_node(
        """
const ed = new P.PermissionEditor({ allow: [] });
const change = ed.grant("fs.read", { actor: "kelly", reason: "onboarding", at: "2026-12-12" });
console.log(JSON.stringify(change));
"""
    )
    change = json.loads(out)
    assert change == {
        "cap": "fs.read", "mode": "allow", "actor": "kelly", "reason": "onboarding",
        "at": "2026-12-12", "before": False, "after": True,
    }


def test_diff_tracks_each_rule_kind_and_reset_restores_baseline():
    out = run_node(
        """
const ed = new P.PermissionEditor({ allow: ["fs.read"], deny: ["fs.delete"] });
const clean = ed.diff();
ed.grant("net.http", { actor: "kelly" });
ed.revoke("fs.read", { actor: "kelly" });
const dirty = ed.diff();
ed.reset();
const restored = { diff: ed.diff(), read: ed.effective("fs.read").allowed,
                   del: ed.effective("fs.delete").allowed,
                   http: ed.effective("net.http").allowed };
console.log(JSON.stringify({ clean, dirty, restored }));
"""
    )
    data = json.loads(out)
    assert data["clean"]["dirty"] is False
    assert data["dirty"]["dirty"] is True
    assert data["dirty"]["allowAdded"] == ["net.http"]
    assert data["dirty"]["denyAdded"] == ["fs.read"]
    assert data["restored"]["diff"]["dirty"] is False
    assert data["restored"]["read"] is True
    assert data["restored"]["del"] is False
    assert data["restored"]["http"] is False


def test_apply_commits_rules_and_returns_an_audit_record():
    out = run_node(
        """
const ed = new P.PermissionEditor({ agent: "planner", allow: [] });
ed.grant("fs.read", { actor: "kelly" });
ed.grant("net.http", { actor: "kelly" });
const record = ed.apply({ actor: "kelly", reason: "task setup", at: "2026-12-12T09:00:00Z" });
const afterApply = ed.diff();
ed.grant("fs.write", { actor: "kelly" });
console.log(JSON.stringify({ record, afterApply, next: ed.diff() }));
"""
    )
    data = json.loads(out)
    assert data["record"]["agent"] == "planner"
    assert data["record"]["actor"] == "kelly"
    assert data["record"]["diff"]["allowAdded"] == ["fs.read", "net.http"]
    assert data["record"]["rules"] == {"allow": ["fs.read", "net.http"], "deny": []}
    assert data["afterApply"]["dirty"] is False
    assert data["next"]["allowAdded"] == ["fs.write"]


def test_render_escapes_agent_labels_and_marks_risk_and_state():
    out = run_node(
        """
const ed = new P.PermissionEditor({
  agent: '<img src=x onerror=alert(1)>',
  catalog: [
    { cap: "fs.read", label: "Read <script> files", risk: "LOW" },
    { cap: "terminal.exec", label: "Shell", risk: "HIGH" },
  ],
  allow: ["fs.read"],
});
ed.grant("terminal.exec", { actor: "kelly", approved: true });
const html = P.renderPermissionsHTML(ed, { title: "Permissions for <planner>" });
console.log(JSON.stringify(html));
"""
    )
    html = json.loads(out)
    assert "<img" not in html and "<script>" not in html and "<planner>" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "Read &lt;script&gt; files" in html
    assert 'data-cap="terminal.exec"' in html
    assert "risk-high" in html
    assert "state-allowed" in html, "an approved grant must render as allowed"
    assert html.count('type="checkbox"') == 2
    assert html.count(" checked") == 2


def test_render_reports_unapplied_changes_then_clean_state():
    out = run_node(
        """
const ed = new P.PermissionEditor({ allow: [] });
const clean = P.renderPermissionsHTML(ed);
ed.grant("fs.read", { actor: "kelly" });
const dirty = P.renderPermissionsHTML(ed);
ed.apply({ actor: "kelly" });
const applied = P.renderPermissionsHTML(ed);
console.log(JSON.stringify({ clean, dirty, applied }));
"""
    )
    data = json.loads(out)
    assert "No unapplied changes" in data["clean"]
    assert "Unapplied changes: 1 grant(s)" in data["dirty"]
    assert "perm-dirty" in data["dirty"]
    assert "No unapplied changes" in data["applied"]


def test_view_wraps_editor_and_renders_into_a_container():
    out = run_node(
        """
const fake = { innerHTML: "" };
const view = P.createPermissionsView({ container: fake, allow: [] });
view.set("fs.read", "allow", { actor: "kelly" });
const rendered = fake.innerHTML;
view.reset();
console.log(JSON.stringify({ rendered, hasRow: rendered.includes('data-cap="fs.read"'),
                             resetClean: view.editor.diff().dirty,
                             readAfterReset: view.editor.effective("fs.read").allowed }));
"""
    )
    data = json.loads(out)
    assert data["hasRow"] is True
    assert data["resetClean"] is False, "reset must leave no unapplied diff"
    assert data["readAfterReset"] is False


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("APEX_142 PASS: deny-wins precedence, specificity, unknown-capability "
              "refusal, approval gating, lockout guard, diff/apply auditing and safe "
              "HTML rendering all verified")
        print("APEX_142_OK")
    raise SystemExit(rc)
