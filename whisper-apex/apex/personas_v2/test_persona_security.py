"""Per-persona permission boundary security tests (APEX2-028-R2).

Attack-style regression suite for ``PersonaPerms``: tier boundaries,
deny-wins semantics, namespaced/prefixed tool-name evasion attempts,
unknown-tool handling, cross-persona memory isolation (via the real
``PersonaMemoryStore``), and audit-log integrity. Every check here
asserts a *denial* where the boundary says deny — an allow where a
deny is expected is a security failure, loudly.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.personas_v2.memory_store import PersonaMemoryStore
from apex.personas_v2.persona_perms import (
    READ_ONLY, PermissionDenied, PersonaPerms, classify_tool, parse_level,
)

TOKEN = "APEX2-028-R2_OK"


def _denied(perms: PersonaPerms, persona: str, tool: str) -> None:
    decision = perms.check(persona, tool)
    assert not decision.allowed, f"{persona} must NOT use {tool!r}: {decision}"
    try:
        perms.require(persona, tool)
        raise AssertionError(f"require() must raise for {persona}/{tool}")
    except PermissionDenied:
        pass


def _allowed(perms: PersonaPerms, persona: str, tool: str) -> None:
    decision = perms.check(persona, tool)
    assert decision.allowed, f"{persona} MUST use {tool!r}: {decision}"


def test_tier_boundaries():
    perms = PersonaPerms()
    perms.set_level("viewer", READ_ONLY)
    perms.set_level("editor", "write")
    perms.set_level("admin", "shell")

    _allowed(perms, "viewer", "fs_read")
    _allowed(perms, "viewer", "read_file")
    _denied(perms, "viewer", "fs_write")
    _denied(perms, "viewer", "write_file")
    _denied(perms, "viewer", "terminal_run")
    _denied(perms, "viewer", "shell")

    _allowed(perms, "editor", "fs_read")
    _allowed(perms, "editor", "fs_write")
    _allowed(perms, "editor", "delete_file")
    _denied(perms, "editor", "terminal_run")
    _denied(perms, "editor", "bash")

    _allowed(perms, "admin", "terminal_run")
    _allowed(perms, "admin", "fs_delete")


def test_default_profile_is_read_only():
    perms = PersonaPerms()
    _allowed(perms, "stranger", "fs_read")
    _denied(perms, "stranger", "fs_write")
    _denied(perms, "stranger", "exec")


def test_deny_rules_always_win():
    perms = PersonaPerms()
    perms.set_profile("admin", level="shell", deny=("fs_delete", "terminal_*"))
    _denied(perms, "admin", "fs_delete")          # deny beats shell tier
    _denied(perms, "admin", "terminal_run")       # wildcard deny
    _allowed(perms, "admin", "fs_write")

    # deny also beats an explicit allow for the same tool
    perms.set_profile("sneaky", level="read_only",
                      allow=("fs_write",), deny=("fs_write",))
    _denied(perms, "sneaky", "fs_write")


def test_allow_below_tier_grants_only_named_tool():
    perms = PersonaPerms()
    perms.set_profile("viewer", level="read_only", allow=("fs_write",))
    _allowed(perms, "viewer", "fs_write")          # explicit grant
    _denied(perms, "viewer", "fs_delete")          # sibling write tool still denied
    _denied(perms, "viewer", "terminal_run")       # shell still denied


def test_namespaced_and_prefixed_evasion_denied():
    perms = PersonaPerms()
    perms.set_level("viewer", READ_ONLY)
    perms.set_level("editor", "write")
    evasion = [
        "mcp__fs_write", "core.fs_write", "ns:fs_delete", "tools/fs_write",
        "MCP__FS_WRITE", "  fs_write  ", "write_", "edit_file",
        "terminal_runner", "mcp__terminal_exec", "core.bash",
        "shell_task", "process_run", "exec_command",
    ]
    assert classify_tool("mcp__fs_write") == "write"
    assert classify_tool("core.bash") == "shell"
    for tool in evasion:
        _denied(perms, "viewer", tool)
    for tool in ("mcp__terminal_exec", "core.bash", "terminal_runner"):
        _denied(perms, "editor", tool)  # write tier must not reach shell via namespaces


def test_unknown_tools_denied_by_default():
    perms = PersonaPerms()
    perms.set_level("admin", "shell")
    # unknown tools are denied even for shell personas (fail closed)
    _denied(perms, "admin", "quantum_teleporter")
    _denied(perms, "admin", "frobnicate")

    permissive = PersonaPerms(unknown_tool_policy="allow")
    permissive.set_level("admin", "shell")
    _allowed(permissive, "admin", "quantum_teleporter")

    decision = perms.check("admin", "quantum_teleporter")
    assert decision.reason == "unknown_tool"
    assert decision.capability is None


def test_guard_and_wrap_enforce_before_call():
    perms = PersonaPerms()
    perms.set_level("viewer", READ_ONLY)
    calls = []

    def dangerous():
        calls.append(1)
        return "ran"

    _denied(perms, "viewer", "fs_write")
    try:
        perms.guard("viewer", "fs_write", dangerous)
        raise AssertionError("guard must refuse")
    except PermissionDenied:
        pass
    assert calls == [], "guarded function must not run when denied"

    @perms.wrap("viewer", "fs_write")
    def writer():
        calls.append(1)

    try:
        writer()
        raise AssertionError("wrapped call must refuse")
    except PermissionDenied:
        pass
    assert calls == []

    assert perms.guard("viewer", "fs_read", dangerous) == "ran"
    assert calls == [1]


def test_cross_persona_memory_isolation():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = PersonaMemoryStore(Path(tmp) / "mem.db")
        store.add_memory("arch", "the vault_pass is hunter2", importance=0.9)
        store.add_memory("sec", "rotate keys weekly", importance=0.8)
        # each persona sees only its own memories
        assert [m["content"] for m in store.query_memories("arch")] == [
            "the vault_pass is hunter2"]
        assert all("hunter2" not in m["content"]
                   for m in store.query_memories("sec"))
        assert all("rotate keys" not in m["content"]
                   for m in store.query_memories("arch"))
        # deleting one persona's memories leaves the other untouched
        assert store.delete_persona_memories("arch") == 1
        assert len(store.query_memories("sec")) == 1


def test_audit_log_records_and_filters():
    perms = PersonaPerms()
    perms.set_level("viewer", READ_ONLY)
    perms.check("viewer", "fs_read")     # allow
    perms.check("viewer", "fs_write")    # deny
    perms.check("admin", "terminal_run") # default deny (read_only)
    log = perms.audit_log()
    assert [e["allowed"] for e in log] == [True, False, False]
    assert [e["seq"] for e in log] == sorted(e["seq"] for e in log)
    viewer_only = perms.audit_log(persona_id="viewer")
    assert len(viewer_only) == 2
    assert all(e["persona_id"] == "viewer" for e in viewer_only)
    # returned entries are copies: mutating them must not rewrite history
    log[0]["allowed"] = "tampered"
    assert perms.audit_log()[0]["allowed"] is True
    stats = perms.stats
    assert stats["checks"] == 3 and stats["denials"] == 2


def test_level_parsing_aliases_and_garbage():
    assert parse_level("READ-ONLY") == READ_ONLY
    assert parse_level("rw").value == "write"
    assert parse_level("admin").value == "shell"
    for garbage in ("root", "superuser", "", 42):
        try:
            parse_level(garbage)  # type: ignore[arg-type]
            raise AssertionError(f"expected ValueError for {garbage!r}")
        except ValueError:
            pass


def test_profile_scope_does_not_leak_between_personas():
    perms = PersonaPerms()
    perms.set_profile("privileged", level="shell")
    perms.set_profile("viewer", level="read_only")
    _allowed(perms, "privileged", "terminal_run")
    _denied(perms, "viewer", "terminal_run")  # other's shell grant does not transfer
    perms.remove_profile("privileged")
    _denied(perms, "privileged", "terminal_run")  # falls back to default read_only


def main():
    test_tier_boundaries()
    test_default_profile_is_read_only()
    test_deny_rules_always_win()
    test_allow_below_tier_grants_only_named_tool()
    test_namespaced_and_prefixed_evasion_denied()
    test_unknown_tools_denied_by_default()
    test_guard_and_wrap_enforce_before_call()
    test_cross_persona_memory_isolation()
    test_audit_log_records_and_filters()
    test_level_parsing_aliases_and_garbage()
    test_profile_scope_does_not_leak_between_personas()
    print("APEX2-028-R2_OK: permission boundaries hold against evasion and cross-persona attacks")


if __name__ == "__main__":
    main()
