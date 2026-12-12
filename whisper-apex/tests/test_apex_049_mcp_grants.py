"""APEX-049: Test temporary expiring capability grants reject expired grants automatically."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.tools.mcp_grants import GrantExpiredError, GrantRegistry


def test_grant_ttl_expiration_and_scope() -> None:
    now = [100.0]
    reg = GrantRegistry(clock=lambda: now[0])

    grant = reg.issue("agent-1", ["fs.read", "browser.navigate"], ttl_seconds=5.0)
    assert reg.verify(grant.grant_id, "fs.read").subject == "agent-1"

    try:
        reg.verify(grant.grant_id, "fs.write")
        raise AssertionError("Expected PermissionError for out-of-scope capability")
    except PermissionError:
        pass

    # Advance clock past TTL
    now[0] = 105.1
    try:
        reg.verify(grant.grant_id, "fs.read")
        raise AssertionError("Expected GrantExpiredError after TTL")
    except GrantExpiredError:
        pass


if __name__ == "__main__":
    test_grant_ttl_expiration_and_scope()
    print("APEX-049 PASS: Scoped capability grants & strict TTL expiration verified.")
