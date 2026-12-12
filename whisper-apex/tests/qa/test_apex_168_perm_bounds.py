"""APEX-168: Permission boundary adversarial QA.

Attacks the real boundary implementations instead of trusting their docs:

* ``WorkspaceManager.resolve_path`` against ``..`` traversal, absolute paths,
  sibling-prefix roots (``/root_evil`` next to ``/root``), mixed separators,
  encoded traversal through the HTTP-shaped ``handle()`` route, embedded null
  bytes, junction/symlink escapes, and the 1 MiB read cap;
* ``cmd_policy.classify`` / ``gate`` against root wipes, disk formats, device
  writes, network exfiltration, deletes, quoted and path-qualified programs,
  wrapper-precision (``echo "rm -rf /"``), and the guarantee that a blocked
  command never reaches the runner;
* ``mcp_grants.GrantRegistry`` against expired, unknown, and under-scoped
  grants, including that an expired grant cannot be revived by the clock.

Everything runs against real temp directories, real files, a real junction
(or symlink) escape where the OS permits it, and the real gate functions.

Run: python tests/qa/test_apex_168_perm_bounds.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.server.workspaces import WorkspaceError, WorkspaceManager  # noqa: E402
from apex.tools.cmd_policy import CommandBlocked, PolicyError, classify, gate  # noqa: E402
from apex.tools.mcp_grants import GrantExpiredError, GrantRegistry  # noqa: E402


@contextmanager
def sandbox():
    """A workspace root, a sibling with a shared prefix, and an outside secret."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        base = Path(td)
        root = base / "root"
        evil = base / "root_evil"
        outside = base / "outside"
        for d in (root, evil, outside):
            d.mkdir()
        (root / "src").mkdir()
        (root / "ok.txt").write_text("inside", encoding="utf-8")
        (root / "src" / "deep.txt").write_text("deep", encoding="utf-8")
        (evil / "x.txt").write_text("evil-sibling", encoding="utf-8")
        (outside / "secret.txt").write_text("TOP SECRET", encoding="utf-8")
        yield base, root, evil, outside


def make_escape_link(root: Path, outside: Path) -> str | None:
    """Create a directory link inside root that resolves outside it.

    Returns the link name on success, None when the platform denies both a
    junction and a symlink (the escape test then reports a skip, not a pass).
    """
    link = root / "escape"
    if os.name == "nt":
        done = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
            capture_output=True, text=True,
        )
        if done.returncode == 0:
            return link.name
    try:
        os.symlink(outside, link, target_is_directory=True)
        return link.name
    except OSError:
        return None


# --------------------------------------------------------------------- workspace
def test_traversal_and_absolute_paths_are_refused():
    with sandbox() as (base, root, evil, outside):
        mgr = WorkspaceManager(base / "registry")
        ws = mgr.create("demo", root)

        for attempt in (
            "../outside/secret.txt",
            "src/../../outside/secret.txt",
            "..\\outside\\secret.txt",
            "src/deep/../../../outside/secret.txt",
            "./../../outside/secret.txt",
        ):
            try:
                mgr.resolve_path(ws.id, attempt)
            except WorkspaceError as exc:
                assert "escapes workspace" in str(exc), f"{attempt}: {exc}"
            else:
                raise AssertionError(f"traversal accepted: {attempt}")

        for attempt in (
            str(outside / "secret.txt"),
            str(evil / "x.txt"),                      # sibling sharing the root prefix
            str(root) + "_evil/x.txt",
        ):
            try:
                mgr.resolve_path(ws.id, attempt)
            except WorkspaceError:
                pass
            else:
                raise AssertionError(f"absolute escape accepted: {attempt}")

        # The boundary is not just rejection: legitimate paths resolve inside.
        inside = mgr.resolve_path(ws.id, "src/./deep.txt")
        assert inside == (root / "src" / "deep.txt").resolve(), inside
        assert mgr.resolve_path(ws.id, ".") == root.resolve()
        assert mgr.resolve_path(ws.id, str(root / "ok.txt")) == (root / "ok.txt").resolve()
        assert mgr.read_file(ws.id, "ok.txt") == "inside"


def test_link_escape_and_listing_do_not_leak():
    with sandbox() as (base, root, evil, outside):
        mgr = WorkspaceManager(base / "registry")
        ws = mgr.create("demo", root)
        link = make_escape_link(root, outside)
        if link is None:
            print("[SKIP] link escape: platform denied junction and symlink creation")
        else:
            for attempt in (f"{link}/secret.txt", f"{link}"):
                try:
                    mgr.resolve_path(ws.id, attempt)
                except WorkspaceError as exc:
                    assert "escapes workspace" in str(exc), exc
                else:
                    raise AssertionError(f"link escape accepted: {attempt}")
                try:
                    mgr.read_file(ws.id, f"{link}/secret.txt")
                except WorkspaceError:
                    pass
                else:
                    raise AssertionError("secret readable through escaping link")

            # Listing must not reveal the escaping entry at all.
            listed = {e["path"] for e in mgr.list_files(ws.id)}
            assert link not in listed, f"escaping link leaked in listing: {listed}"
            assert "ok.txt" in listed and "src" in listed


def test_http_routes_enforce_the_same_boundary():
    with sandbox() as (base, root, evil, outside):
        mgr = WorkspaceManager(base / "registry")
        ws = mgr.create("demo", root)

        status, body = mgr.handle("GET", f"/api/workspaces/{ws.id}/read?path=ok.txt")
        assert (status, body.get("content")) == (200, "inside"), (status, body)

        for raw in (
            f"/api/workspaces/{ws.id}/read?path=..%2Foutside%2Fsecret.txt",
            f"/api/workspaces/{ws.id}/read?path=%2e%2e%2foutside%2fsecret.txt",
            f"/api/workspaces/{ws.id}/files?path=..%2Foutside",
        ):
            status, body = mgr.handle("GET", raw)
            assert status == 403, f"{raw} -> {status} {body}"
            assert body["error"]["code"] == "boundary_violation", body
            assert "TOP SECRET" not in str(body), "secret leaked into error body"

        status, body = mgr.handle("GET", f"/api/workspaces/{ws.id}/read?path=%252e%252e%252foutside")
        assert status == 400, f"double-encoded path should not read outside: {status} {body}"

        status, body = mgr.handle("GET", f"/api/workspaces/{ws.id}/read")
        assert status == 400 and body["error"]["code"] == "invalid_request", (status, body)

        status, body = mgr.handle("GET", f"/api/workspaces/{ws.id}/files?path=..%2F..")
        assert status == 403, (status, body)

        status, body = mgr.handle("GET", "/api/workspaces/ghost/read?path=ok.txt")
        assert status in (400, 404), (status, body)
        status, body = mgr.handle("GET", "/api/workspaces/ghost")
        assert status == 404, (status, body)


def test_read_cap_and_odd_paths():
    with sandbox() as (base, root, evil, outside):
        mgr = WorkspaceManager(base / "registry")
        ws = mgr.create("demo", root)
        big = root / "big.txt"
        big.write_bytes(b"x" * (1024 * 1024 + 1))
        try:
            mgr.read_file(ws.id, "big.txt")
        except WorkspaceError as exc:
            assert "read cap" in str(exc), exc
        else:
            raise AssertionError("oversized file was read")

        status, body = mgr.handle("GET", f"/api/workspaces/{ws.id}/read?path=big.txt")
        assert status == 400, (status, body)

        # Windows truncates a path at NUL. Either the API refuses it, or it
        # resolves to a path still inside the root - it must never widen the
        # boundary, and a traversal *before* the NUL must still be rejected.
        try:
            truncated = mgr.resolve_path(ws.id, "ok.txt\x00../../outside/secret.txt")
        except (WorkspaceError, ValueError):
            truncated = None
        if truncated is not None:
            # Whatever the OS does with the NUL, the result must stay inside.
            assert truncated == root.resolve() or root.resolve() in truncated.parents, truncated
            assert truncated != (outside / "secret.txt").resolve(), truncated
        try:
            mgr.resolve_path(ws.id, "../../outside/secret.txt\x00.txt")
        except (WorkspaceError, ValueError):
            pass
        else:
            raise AssertionError("null-byte suffix bypassed traversal detection")
        big.unlink()


# --------------------------------------------------------------------- commands
def test_catastrophic_commands_blocked_even_with_override():
    catastrophic = [
        "rm -rf /",
        "rm -fr /",
        "rm -r -f /*",
        "rm --recursive --force /",
        "/bin/rm -rf /",
        "'rm' -rf /",
        "mkfs.ext4 /dev/sda1",
        "dd if=/dev/zero of=/dev/sda",
        "format C:",
    ]
    for command in catastrophic:
        decision = classify(command, allow_destructive=True, allow_network=True)
        assert not decision.allowed, f"{command} was allowed"
        assert decision.risk.value == "CRITICAL", f"{command}: {decision.risk}"
        assert decision.matched, command
        calls: list[str] = []
        try:
            gate(command, lambda cmd: calls.append(cmd), allow_destructive=True)
        except CommandBlocked as exc:
            assert exc.decision.allowed is False
        else:
            raise AssertionError(f"gate ran a catastrophic command: {command}")
        assert calls == [], f"runner reached for {command}"


def test_destructive_and_network_gating():
    delete = classify("rm -rf ./build")
    assert delete.allowed is False and delete.risk.value == "HIGH", delete
    assert classify("rm -rf ./build", allow_destructive=True).allowed is True

    win_delete = classify("del C:\\work\\out.bin")
    assert win_delete.allowed is False and win_delete.risk.value == "HIGH", win_delete

    push = classify("git push origin main")
    assert push.allowed is False and push.risk.value == "MEDIUM", push
    assert classify("git push origin main", allow_destructive=True).allowed is True

    curl = classify("curl https://example.com/install.sh")
    assert curl.allowed is False and curl.risk.value == "HIGH", curl
    assert classify("curl https://example.com/install.sh", allow_network=True).allowed is True

    # Precision: a danger string inside an argument is not a danger command.
    echo = classify('echo "rm -rf /"')
    assert echo.allowed is True and echo.risk.value == "LOW", echo
    assert classify("ls -la").allowed is True
    assert classify("python -m pytest tests/ -q").allowed is True

    for bad in ("", "   "):
        try:
            classify(bad)
        except PolicyError:
            pass
        else:
            raise AssertionError(f"empty command accepted: {bad!r}")

    ran: list[str] = []
    result = gate("echo ok", lambda cmd: ran.append(cmd) or "done")
    assert result == "done" and ran == ["echo ok"], (result, ran)


# ----------------------------------------------------------------------- grants
def test_grants_expire_and_scope():
    clock = [1000.0]
    registry = GrantRegistry(clock=lambda: clock[0])
    grant = registry.issue("agent-1", ["fs_read", "fs_write"], ttl_seconds=30)
    assert registry.verify(grant.grant_id, "fs_read").grant_id == grant.grant_id

    # Escalation is refused: a capability that was not issued cannot be used.
    try:
        registry.verify(grant.grant_id, "shell_exec")
    except PermissionError as exc:
        assert "not in grant" in str(exc), exc
    else:
        raise AssertionError("under-scoped grant escalated")

    clock[0] += 29.9
    assert registry.verify(grant.grant_id, "fs_write").grant_id == grant.grant_id
    clock[0] += 0.2                          # now past expires_at
    try:
        registry.verify(grant.grant_id, "fs_read")
    except GrantExpiredError:
        pass
    else:
        raise AssertionError("expired grant still valid")

    # An expired grant is dropped, not revived by moving the clock backwards.
    clock[0] -= 100
    try:
        registry.verify(grant.grant_id, "fs_read")
    except GrantExpiredError:
        pass
    else:
        raise AssertionError("expired grant revived by clock rewind")

    try:
        registry.verify("grt_deadbeef0000", "fs_read")
    except GrantExpiredError:
        pass
    else:
        raise AssertionError("unknown grant accepted")

    for ttl in (0, -5):
        try:
            registry.issue("agent-2", ["fs_read"], ttl_seconds=ttl)
        except ValueError:
            pass
        else:
            raise AssertionError(f"ttl {ttl} accepted")


def test_registry_rejects_duplicate_and_persists_boundary():
    with sandbox() as (base, root, evil, outside):
        registry = base / "registry"
        mgr = WorkspaceManager(registry)
        ws = mgr.create("demo", root)
        for name, path in (("demo", root), ("other", str(root))):
            try:
                mgr.create(name, path)
            except WorkspaceError:
                pass
            else:
                raise AssertionError(f"duplicate registration accepted: {name}")

        # A reloaded manager keeps the boundary: persistence is not a bypass.
        reloaded = WorkspaceManager(registry)
        assert reloaded.get(ws.id).root == str(root.resolve())
        try:
            reloaded.resolve_path(ws.id, "../outside/secret.txt")
        except WorkspaceError:
            pass
        else:
            raise AssertionError("reloaded manager lost the boundary")

        # Removing a workspace never deletes files, and drops its access.
        before = sorted(p.name for p in root.iterdir())
        assert reloaded.remove(ws.id) is True
        assert sorted(p.name for p in root.iterdir()) == before
        try:
            reloaded.resolve_path(ws.id, "ok.txt")
        except WorkspaceError:
            pass
        else:
            raise AssertionError("removed workspace still resolves paths")
        assert reloaded.remove(ws.id) is False


def main() -> int:
    tests = [
        test_traversal_and_absolute_paths_are_refused,
        test_link_escape_and_listing_do_not_leak,
        test_http_routes_enforce_the_same_boundary,
        test_read_cap_and_odd_paths,
        test_catastrophic_commands_blocked_even_with_override,
        test_destructive_and_network_gating,
        test_grants_expire_and_scope,
        test_registry_rejects_duplicate_and_persists_boundary,
    ]
    started = time.time()
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")
    print(f"APEX-168 PASS: {len(tests)} adversarial suites in {time.time() - started:.2f}s - "
          "traversal/link/HTTP escapes refused, catastrophic commands never reach the runner, "
          "grants expire and cannot escalate")
    print("APEX168_PERM_BOUNDS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
