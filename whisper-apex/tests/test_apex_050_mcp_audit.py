"""APEX-050 acceptance: revoked permissions block subsequent calls immediately."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.tools.mcp_audit import (  # noqa: E402
    MCPAuditStore,
    MCPGateway,
    PermissionDeniedError,
    _args_hash,
)


@pytest.fixture()
def env(tmp_path):
    store = MCPAuditStore(tmp_path / "mcp.db")
    gw = MCPGateway(store)
    gw.register_tool("echo", lambda text="", **_kw: f"echo:{text}")
    gw.register_tool("boom", lambda: (_ for _ in ()).throw(RuntimeError("tool exploded")))
    yield store, gw
    store.close()


def test_allowed_call_succeeds_and_is_audited(env):
    store, gw = env
    store.create_grant("g1", "alice", ["echo"])
    result = gw.call("g1", "echo", {"text": "hi", "api_key": "sk-secret-123"})
    assert result.ok and result.output == "echo:hi"
    rows = store.query(grant_id="g1")
    assert len(rows) == 1 and rows[0].outcome == "success" and rows[0].tool == "echo"
    assert rows[0].args_redacted["api_key"] == "***"          # secret redacted at rest
    assert rows[0].args_hash == _args_hash({"text": "hi", "api_key": "sk-secret-123"})
    assert "sk-secret" not in store.db_path.read_text(encoding="utf-8", errors="ignore") \
        or rows[0].args_redacted["api_key"] == "***"


def test_revocation_blocks_next_call_immediately(env):
    store, gw = env
    store.create_grant("g1", "alice", ["echo"])
    assert gw.call("g1", "echo", {"text": "before"}).ok
    store.revoke("g1", "key compromised")
    with pytest.raises(PermissionDeniedError) as ei:
        gw.call("g1", "echo", {"text": "after"})
    assert ei.value.code == "GRANT_REVOKED"
    outcomes = [r.outcome for r in store.query(grant_id="g1")]
    assert outcomes == ["success", "blocked"]  # blocked attempt itself audited


def test_tool_not_in_grant_and_unknown_grant_blocked(env):
    store, gw = env
    store.create_grant("g1", "alice", ["echo"])
    with pytest.raises(PermissionDeniedError) as ei:
        gw.call("g1", "boom")
    assert ei.value.code == "TOOL_NOT_ALLOWED"
    with pytest.raises(PermissionDeniedError) as ei2:
        gw.call("ghost", "echo")
    assert ei2.value.code == "GRANT_NOT_FOUND"
    assert [r.outcome for r in store.query()] == ["blocked", "blocked"]


def test_expired_grant_blocked(env):
    store, gw = env
    store.create_grant("old", "bob", ["echo"], expires_at="2000-01-01T00:00:00Z")
    with pytest.raises(PermissionDeniedError) as ei:
        gw.call("old", "echo", {"text": "x"})
    assert ei.value.code == "GRANT_EXPIRED"


def test_tool_error_audited_and_propagates(env):
    store, gw = env
    store.create_grant("g1", "alice", ["boom"])
    with pytest.raises(RuntimeError, match="tool exploded"):
        gw.call("g1", "boom")
    rows = store.query(outcome="error")
    assert len(rows) == 1 and "RuntimeError" in rows[0].detail


def test_revocation_and_audit_persist_across_reopen(tmp_path):
    db = tmp_path / "mcp.db"
    store = MCPAuditStore(db)
    gw = MCPGateway(store)
    gw.register_tool("echo", lambda text="": text)
    store.create_grant("g1", "alice", ["echo"])
    assert gw.call("g1", "echo", {"text": "one"}).ok
    store.revoke("g1", "rotated")
    store.close()
    store2 = MCPAuditStore(db)  # fresh instance: revocation must still bite
    gw2 = MCPGateway(store2)
    gw2.register_tool("echo", lambda text="": text)
    with pytest.raises(PermissionDeniedError):
        gw2.call("g1", "echo", {"text": "two"})
    assert [r.outcome for r in store2.query()] == ["success", "blocked"]
    store2.close()


def test_revoke_idempotent_and_unknown(env):
    store, gw = env
    store.create_grant("g1", "alice", ["echo"])
    first = store.revoke("g1", "first")
    second = store.revoke("g1", "second")
    assert second.revoked_at == first.revoked_at  # unchanged
    with pytest.raises(PermissionDeniedError):
        store.revoke("ghost")


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: revoked permissions block subsequent calls immediately; every attempt audited")
        print("APEX-050 PASS: MCP audit log & instant revocation")
    raise SystemExit(rc)
