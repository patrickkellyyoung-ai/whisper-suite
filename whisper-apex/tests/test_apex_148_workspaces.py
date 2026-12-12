# APEX-148: workspace boundary manager API tests.
#
# Acceptance: executable verification of the workspace boundary API -
# registry persistence, traversal/symlink escape denials, HTTP-shaped
# routing, read caps, and removal never touching files on disk.
#
# Run: python tests/test_apex_148_workspaces.py
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.server.workspaces import (  # noqa: E402
    MAX_READ_BYTES,
    WorkspaceError,
    WorkspaceManager,
)


def make_tree(base: Path) -> Path:
    ws_root = base / "proj"
    (ws_root / "src").mkdir(parents=True)
    (ws_root / "src" / "main.py").write_text("print('hello')\n", encoding="utf-8")
    (ws_root / "README.md").write_text("# Proj\n", encoding="utf-8")
    outside = base / "outside.txt"
    outside.write_text("secret outside\n", encoding="utf-8")
    return ws_root


def expect_ws_error(fn, needle: str = ""):
    try:
        fn()
    except WorkspaceError as exc:
        assert needle in str(exc), (needle, str(exc))
        return
    raise AssertionError(f"expected WorkspaceError containing {needle!r}")


# --------------------------------------------------------------------------
def test_registry_crud_and_persistence():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        proj = make_tree(td)
        mgr = WorkspaceManager(td / "state")
        ws = mgr.create("My Project", proj)
        assert ws.id == "my-project" and ws.name == "My Project"
        assert Path(ws.root) == proj.resolve()
        assert [w.id for w in mgr.list()] == ["my-project"]
        assert mgr.get("my-project").root == ws.root

        # Duplicates by name and by canonical root are rejected.
        expect_ws_error(lambda: mgr.create("My Project", td), "already registered")
        expect_ws_error(lambda: mgr.create("other", proj), "already registered")
        expect_ws_error(lambda: mgr.create("ghost", td / "missing"), "does not exist")
        expect_ws_error(lambda: mgr.create("", proj), "non-empty")

        # Persistence: a fresh manager over the same base reloads it.
        reloaded = WorkspaceManager(td / "state")
        assert [w.id for w in reloaded.list()] == ["my-project"]

        assert mgr.remove("my-project") is True
        assert mgr.remove("my-project") is False
        assert mgr.list() == []
        # Removal is registry-only: files intact.
        assert (proj / "src" / "main.py").read_text(encoding="utf-8") == "print('hello')\n"


def test_boundary_resolution_and_symlink_escape():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        proj = make_tree(td)
        mgr = WorkspaceManager(td / "state")
        ws = mgr.create("proj", proj)

        assert mgr.resolve_path(ws.id, "src/main.py") == (proj / "src" / "main.py").resolve()
        assert mgr.resolve_path(ws.id, str(proj / "README.md")) == (proj / "README.md").resolve()
        assert mgr.read_file(ws.id, "src/main.py") == "print('hello')\n"

        expect_ws_error(lambda: mgr.resolve_path(ws.id, "../outside.txt"), "escapes")
        expect_ws_error(lambda: mgr.resolve_path(ws.id, "src/../../outside.txt"), "escapes")
        expect_ws_error(lambda: mgr.resolve_path(ws.id, str(td / "outside.txt")), "escapes")
        expect_ws_error(lambda: mgr.read_file(ws.id, "../outside.txt"), "escapes")

        # Symlink inside the tree pointing outside is caught by resolve().
        link = proj / "escape_link"
        try:
            link.symlink_to(td / "outside.txt")
        except OSError:
            link = None  # platform forbids symlinks; traversal checks above still stand
        if link is not None:
            expect_ws_error(lambda: mgr.resolve_path(ws.id, "escape_link"), "escapes")
            listed = {e["path"] for e in mgr.list_files(ws.id)}
            assert "escape_link" not in listed


def test_http_shaped_api():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        proj = make_tree(td)
        mgr = WorkspaceManager(td / "state")

        status, payload = mgr.handle("GET", "/api/workspaces")
        assert status == 200 and payload == {"workspaces": []}

        status, payload = mgr.handle("POST", "/api/workspaces",
                                     {"name": "Demo WS", "path": str(proj)})
        assert status == 201 and payload["workspace"]["id"] == "demo-ws", payload

        status, payload = mgr.handle("GET", "/api/workspaces/demo-ws")
        assert status == 200 and payload["workspace"]["name"] == "Demo WS"

        status, payload = mgr.handle("GET", "/api/workspaces/demo-ws/files?path=src")
        assert status == 200
        assert [e["path"] for e in payload["entries"]] == ["main.py"], payload

        status, payload = mgr.handle("GET", "/api/workspaces/demo-ws/read?path=src/main.py")
        assert status == 200 and payload["content"] == "print('hello')\n"

        status, payload = mgr.handle("GET", "/api/workspaces/demo-ws/read?path=../outside.txt")
        assert status == 403 and payload["error"]["code"] == "boundary_violation", payload

        status, payload = mgr.handle("GET", "/api/workspaces/demo-ws/read")
        assert status == 400 and payload["error"]["code"] == "invalid_request"

        status, payload = mgr.handle("GET", "/api/workspaces/nope")
        assert status == 404 and payload["error"]["code"] == "not_found"

        status, payload = mgr.handle("DELETE", "/api/workspaces/demo-ws")
        assert status == 200 and payload == {"deleted": "demo-ws"}
        assert (proj / "src" / "main.py").is_file(), "DELETE must not touch files"

        status, _ = mgr.handle("DELETE", "/api/workspaces/demo-ws")
        assert status == 404
        status, _ = mgr.handle("PUT", "/api/workspaces")
        assert status == 405
        status, _ = mgr.handle("GET", "/elsewhere")
        assert status == 404


def test_read_cap_and_binary_rejection():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        proj = make_tree(td)
        (proj / "big.txt").write_text("x" * (MAX_READ_BYTES + 1), encoding="utf-8")
        (proj / "bin.dat").write_bytes(b"\xff\xfe\x00\x01")
        mgr = WorkspaceManager(td / "state")
        ws = mgr.create("proj", proj)
        expect_ws_error(lambda: mgr.read_file(ws.id, "big.txt"), "read cap")
        try:
            mgr.read_file(ws.id, "bin.dat")
        except UnicodeDecodeError:
            pass
        else:
            raise AssertionError("binary file read as text without error")


test_registry_crud_and_persistence()
test_boundary_resolution_and_symlink_escape()
test_http_shaped_api()
test_read_cap_and_binary_rejection()

print("APEX-148 PASS: workspace boundary manager enforces root containment, persists registry, never deletes files")
print("APEX148_WORKSPACES_OK")
