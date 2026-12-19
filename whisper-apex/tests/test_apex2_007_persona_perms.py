"""APEX2-007 acceptance: per-persona tool permission profiles (read-only vs write vs shell).

Run: python tests/test_apex2_007_persona_perms.py   (from whisper_apex root)
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.personas_v2.persona_perms import (  # noqa: E402
    PermissionDenied,
    PermissionLevel,
    PermissionProfile,
    PersonaPerms,
    READ_ONLY,
    SHELL,
    TOKEN,
    WRITE,
    classify_tool,
    parse_level,
)


def test_default_read_only_denies_write_and_shell():
    p = PersonaPerms()
    assert p.default_level == READ_ONLY
    d = p.check("alice", "fs_read")
    assert d.allowed is True and d.reason == "capability_granted" and d.capability == "read"
    w = p.check("alice", "fs_write")
    assert w.allowed is False and w.reason == "capability_not_granted" and w.capability == "write"
    s = p.check("alice", "terminal_runner")
    assert s.allowed is False and s.reason == "capability_not_granted" and s.capability == "shell"
    assert p.check("alice", "fs_dir").allowed is True


def test_write_level_allows_file_mutation_but_not_shell():
    p = PersonaPerms()
    p.set_profile("coder", WRITE)
    for tool in ("fs_read", "fs_write", "fs_edit", "fs_delete", "apply_patch"):
        assert p.is_allowed("coder", tool), tool
    denied = p.check("coder", "terminal_runner")
    assert denied.allowed is False and denied.reason == "capability_not_granted"
    assert p.check("coder", "process_mgr").allowed is False
    assert p.check("coder", "bash").allowed is False


def test_shell_level_allows_all_tiers():
    p = PersonaPerms()
    p.set_level("operator", "shell")
    assert p.get_profile("operator").level == SHELL
    assert p.get_profile("operator").capabilities == frozenset({"read", "write", "shell"})
    for tool in ("fs_read", "grep", "fs_write", "fs_edit", "terminal_runner", "process_mgr", "mcp_exec", "shell"):
        d = p.check("operator", tool)
        assert d.allowed is True, (tool, d)
        assert d.reason == "capability_granted"


def test_explicit_allow_grants_specific_tool_to_lower_tier():
    p = PersonaPerms()
    p.set_profile("analyst", READ_ONLY, allow=("terminal_run*",))
    # Specific allow pattern grants the shell tool.
    d = p.check("analyst", "terminal_runner")
    assert d.allowed is True and d.reason == "allowed_by_rule"
    assert d.matched_rule == "terminal_run*" and d.capability == "shell"
    # Other shell tools remain denied.
    other = p.check("analyst", "process_mgr")
    assert other.allowed is False and other.reason == "capability_not_granted"
    # A wildcard allow pattern can also grant writes.
    p.set_profile("editor", WRITE, allow=("terminal_runner",))
    assert p.is_allowed("editor", "fs_write") is True
    assert p.is_allowed("editor", "terminal_runner") is True
    assert p.is_allowed("editor", "terminal_audit") is False


def test_deny_rule_always_wins_over_allow_and_tier():
    p = PersonaPerms()
    p.set_profile("ops", SHELL, allow=("terminal_*",), deny=("terminal_runner", "fs_delete"))
    blocked = p.check("ops", "terminal_runner")
    assert blocked.allowed is False and blocked.reason == "denied_by_rule"
    assert blocked.matched_rule == "terminal_runner"
    assert p.is_allowed("ops", "terminal_audit") is True
    assert p.check("ops", "fs_delete").allowed is False
    assert p.is_allowed("ops", "fs_write") is True
    # Universal deny pattern blocks even read tools.
    p.set_profile("locked", SHELL, deny=("*",))
    for tool in ("fs_read", "fs_write", "terminal_runner"):
        d = p.check("locked", tool)
        assert d.allowed is False and d.reason == "denied_by_rule" and d.matched_rule == "*"


def test_unknown_tools_are_denied_by_default_and_configurable():
    p = PersonaPerms()
    d = p.check("alice", "mystery_tool")
    assert d.allowed is False and d.reason == "unknown_tool" and d.capability is None
    # Explicit allow rule can still open a specific unknown tool.
    p.set_profile("alice", READ_ONLY, allow=("mystery_*",))
    d2 = p.check("alice", "mystery_tool")
    assert d2.allowed is True and d2.reason == "allowed_by_rule"
    # Policy-level allow lets all unknowns through, except explicit denies.
    relaxed = PersonaPerms(unknown_tool_policy="allow")
    relaxed.set_profile("bob", WRITE, deny=("mystery_blocked",))
    assert relaxed.check("bob", "mystery_tool").allowed is True
    assert relaxed.check("bob", "mystery_tool").reason == "unknown_tool_allowed"
    assert relaxed.check("bob", "mystery_blocked").allowed is False


def test_per_persona_isolation_and_default_fallback():
    p = PersonaPerms(default_level="write")
    p.set_profile("reader", READ_ONLY)
    p.set_profile("runner", SHELL)
    assert p.is_allowed("reader", "fs_write") is False
    assert p.is_allowed("runner", "fs_write") is True
    assert p.is_allowed("unregistered", "fs_write") is True  # default_level
    assert p.is_allowed("unregistered", "terminal_runner") is False
    assert p.has_profile("reader") and not p.has_profile("unregistered")
    assert p.remove_profile("reader") is True
    assert p.remove_profile("reader") is False
    # After removal the persona falls back to the default (write).
    assert p.is_allowed("reader", "fs_write") is True
    assert p.is_allowed("reader", "terminal_runner") is False


def test_require_guard_and_wrap_enforce_at_call_site():
    p = PersonaPerms()
    p.set_profile("coder", WRITE)
    p.set_profile("operator", SHELL)

    calls = []

    def touch_file(text: str) -> str:
        calls.append(text)
        return f"wrote:{text}"

    def run_shell() -> str:
        calls.append("shell")
        return "shell-ran"

    # Allowed guard runs fn and returns its value.
    assert p.guard("coder", "fs_write", touch_file, "hello") == "wrote:hello"
    assert calls == ["hello"]

    # Denied guard must not invoke fn and must raise PermissionDenied with decision.
    try:
        p.guard("coder", "terminal_runner", run_shell)
    except PermissionDenied as exc:
        assert exc.decision.persona_id == "coder"
        assert exc.decision.tool == "terminal_runner"
        assert exc.decision.reason == "capability_not_granted"
    else:
        raise AssertionError("expected PermissionDenied")
    assert calls == ["hello"]

    # require returns the decision when allowed.
    decision = p.require("operator", "terminal_runner")
    assert decision.allowed is True

    # wrap decorator preserves metadata and enforces on every call.
    @p.wrap("coder", "fs_read")
    def read_file(path: str) -> str:
        """Read a file."""
        return f"contents:{path}"

    assert read_file("a.txt") == "contents:a.txt"
    assert read_file.__name__ == "read_file" and read_file.__doc__ == "Read a file."

    @p.wrap("coder", "terminal_runner")
    def dangerous() -> str:
        calls.append("dangerous")
        return "boom"

    try:
        dangerous()
    except PermissionDenied:
        pass
    else:
        raise AssertionError("expected PermissionDenied from wrapped shell tool")
    assert calls == ["hello"]


def test_audit_log_records_all_decisions_and_filters():
    p = PersonaPerms(max_audit=10)
    p.set_profile("alice", READ_ONLY)
    p.set_profile("bob", SHELL)
    p.check("alice", "fs_read")
    p.check("alice", "fs_write")
    p.check("bob", "terminal_runner")
    p.check("alice", "fs_dir")

    log = p.audit_log()
    assert len(log) == 4
    assert [e["seq"] for e in log] == [1, 2, 3, 4]
    assert [e["allowed"] for e in log] == [True, False, True, True]
    assert log[1]["reason"] == "capability_not_granted"
    assert all("timestamp" in e for e in log)

    alice = p.audit_log(persona_id="alice")
    assert len(alice) == 3 and all(e["persona_id"] == "alice" for e in alice)
    assert len(p.audit_log(limit=2)) == 2
    assert p.audit_log(limit=2)[-1]["seq"] == 4
    assert p.audit_log(persona_id="nobody") == []
    assert p.audit_log(limit=0) == []

    stats = p.stats
    assert stats == {"checks": 4, "allowed": 3, "denials": 1, "audit_entries": 4, "profiles": 2}

    # Bounded log keeps only the most recent entries.
    for i in range(8):
        p.check("bob", "fs_read")
    assert len(p.audit_log()) == 10
    assert p.audit_log()[-1]["seq"] == 12
    p.clear_audit()
    assert p.audit_log() == []


def test_mode_validation_and_invalid_inputs():
    def expect(exc_type, fn):
        try:
            fn()
        except exc_type:
            return
        raise AssertionError(f"expected {exc_type.__name__}")

    expect(ValueError, lambda: PersonaPerms(default_level="superuser"))
    expect(ValueError, lambda: PersonaPerms(unknown_tool_policy="maybe"))
    expect(ValueError, lambda: PersonaPerms(max_audit=-1))
    expect(ValueError, lambda: PersonaPerms(max_audit=True))

    p = PersonaPerms()
    expect(ValueError, lambda: p.set_profile("", READ_ONLY))
    expect(ValueError, lambda: p.set_profile("   ", READ_ONLY))
    expect(ValueError, lambda: p.set_profile(123, READ_ONLY))
    expect(ValueError, lambda: p.set_profile("x", "nonsense"))
    expect(ValueError, lambda: p.set_profile("x", READ_ONLY, allow=("",)))
    expect(TypeError, lambda: p.set_profile("x", READ_ONLY, allow=(123,)))
    expect(ValueError, lambda: p.check("x", ""))
    expect(ValueError, lambda: p.check("x", "   "))
    expect(ValueError, lambda: p.check("", "fs_read"))
    expect(ValueError, lambda: p.audit_log(limit=-1))
    expect(TypeError, lambda: p.load_profiles("not-a-mapping"))
    expect(ValueError, lambda: p.load_profiles({"x": {"level": "shell", "bogus": 1}}))
    expect(TypeError, lambda: p.load_profiles({"x": 42}))
    expect(TypeError, lambda: p.guard("x", "fs_read", "not-callable"))
    expect(TypeError, lambda: classify_tool(123))
    expect(ValueError, lambda: classify_tool(""))
    # Failed set_profile must not create a profile.
    assert p.profiles() == {}


def test_classify_tool_categories_namespaces_and_case():
    assert classify_tool("fs_read") == "read"
    assert classify_tool("FS_READ") == "read"
    assert classify_tool("  read_file  ") == "read"
    assert classify_tool("fs_dir") == "read"
    assert classify_tool("grep") == "read"
    assert classify_tool("fs_write") == "write"
    assert classify_tool("fs_edit") == "write"
    assert classify_tool("apply_patch") == "write"
    assert classify_tool("terminal_runner") == "shell"
    assert classify_tool("Terminal_Runner") == "shell"
    assert classify_tool("process_mgr") == "shell"
    assert classify_tool("bash") == "shell"
    assert classify_tool("mcp__fs_read") == "read"
    assert classify_tool("mcp__fs_write") == "write"
    assert classify_tool("mcp__terminal_runner") == "shell"
    assert classify_tool("core.fs_edit") == "write"
    assert classify_tool("ns:fs_read") == "read"
    assert classify_tool("write_report") == "write"
    assert classify_tool("list_agents") == "read"
    assert classify_tool("totally_unknown") is None


def test_level_parsing_and_profile_immutability():
    for raw in ("read_only", "readonly", "READ-ONLY", " read only ", "ro", "r"):
        assert parse_level(raw) == READ_ONLY
    for raw in ("write", "WRITE", "read-write", "rw", "edit"):
        assert parse_level(raw) == WRITE
    for raw in ("shell", "SHELL", "sh", "admin", "full"):
        assert parse_level(raw) == SHELL
    assert parse_level(PermissionLevel.SHELL) == SHELL
    try:
        parse_level("root")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")

    profile = PermissionProfile(level="write", allow=["FS_Read_*", "fs_read_*"], deny=("terminal_*",))
    assert profile.level == WRITE
    assert profile.allow == ("fs_read_*",)  # deduplicated + lowercased
    assert profile.deny == ("terminal_*",)
    try:
        profile.level = SHELL  # frozen
    except Exception:
        pass
    else:
        raise AssertionError("PermissionProfile must be immutable")


def test_load_profiles_and_snapshot():
    p = PersonaPerms(default_level="read_only", max_audit=5)
    count = p.load_profiles({
        "alice": "read_only",
        "bob": "write",
        "carol": {"level": "shell", "allow": ["fs_read"], "deny": ["terminal_runner"]},
        "dave": PermissionProfile(level=READ_ONLY, allow=("terminal_audit",)),
    })
    assert count == 4
    assert p.snapshot()["stats"] == {"checks": 0, "allowed": 0, "denials": 0}
    assert p.is_allowed("bob", "fs_write") and not p.is_allowed("bob", "terminal_runner")
    assert p.is_allowed("carol", "fs_write") and not p.is_allowed("carol", "terminal_runner")
    assert p.is_allowed("dave", "terminal_audit") and not p.is_allowed("dave", "fs_write")

    snap = p.snapshot()
    assert snap["default_level"] == "read_only"
    assert snap["unknown_tool_policy"] == "deny"
    assert snap["max_audit"] == 5
    assert snap["profiles"]["carol"] == {
        "level": "shell",
        "allow": ["fs_read"],
        "deny": ["terminal_runner"],
    }
    assert snap["profiles"]["dave"]["allow"] == ["terminal_audit"]
    assert snap["stats"] == {"checks": 6, "allowed": 3, "denials": 3}

    # Profiles restored from a snapshot reproduce the same decisions.
    restored = PersonaPerms(
        default_level=snap["default_level"],
        unknown_tool_policy=snap["unknown_tool_policy"],
        max_audit=snap["max_audit"],
    )
    restored.load_profiles(snap["profiles"])
    for pid in ("alice", "bob", "carol", "dave"):
        for tool in ("fs_read", "fs_write", "terminal_runner", "terminal_audit"):
            assert restored.is_allowed(pid, tool) == p.is_allowed(pid, tool), (pid, tool)

    assert p.clear_profiles() == 4
    assert p.profiles() == {}
    assert p.is_allowed("alice", "fs_write") is False  # back to default read_only


def test_thread_safety_under_concurrent_checks():
    p = PersonaPerms(max_audit=200, default_level="read_only")
    p.set_profile("reader", READ_ONLY)
    p.set_profile("coder", WRITE)
    p.set_profile("operator", SHELL)

    cases = [
        ("reader", "fs_read", True),
        ("reader", "fs_write", False),
        ("reader", "terminal_runner", False),
        ("coder", "fs_write", True),
        ("coder", "terminal_runner", False),
        ("operator", "terminal_runner", True),
        ("operator", "fs_write", True),
    ]
    errors = []
    iterations = 40

    def worker(worker_id: int) -> None:
        try:
            for i in range(iterations):
                pid, tool, expected = cases[(worker_id + i) % len(cases)]
                decision = p.check(pid, tool)
                if decision.allowed is not expected:
                    errors.append((worker_id, i, pid, tool, decision))
        except Exception as exc:  # pragma: no cover - surfaced via errors list
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors[:3]
    total = 8 * iterations
    stats = p.stats
    assert stats["checks"] == total
    assert stats["allowed"] + stats["denials"] == total
    expected_denials = sum(
        1 for w in range(8) for i in range(iterations)
        if cases[(w + i) % len(cases)][2] is False
    )
    assert stats["denials"] == expected_denials
    # Audit log stays bounded and sequence numbers stay unique.
    log = p.audit_log()
    assert len(log) == 200
    assert [e["seq"] for e in log] == list(range(total - 199, total + 1))


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"APEX2-007 PASS: persona permission profiles ({len(tests)} tests)")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
