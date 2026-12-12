"""APEX-148: workspace boundary manager API.

Owns the set of project workspaces an APEX server may touch and
enforces the boundary on every path it resolves:

* Workspaces are registered by canonical root path (duplicates by
  name or root are rejected) and persisted to a JSON registry file
  written atomically - a new manager over the same base reloads them.
* `resolve_path` accepts only paths that stay inside the workspace
  after full resolution (``Path.resolve()`` follows symlinks, so a
  symlink pointing outside is caught, not just ``..`` spelling).
* The transport-agnostic `handle()` exposes the HTTP-shaped surface
  (list/create/get/delete workspaces, list/read files) returning
  ``(status, payload)`` with a consistent ``{"error": {...}}``
  envelope - any host server can mount it unchanged.
* Unregistering a workspace NEVER deletes its files; removal is
  registry-only, exactly like the model registry.
"""
from __future__ import annotations

import json
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse


class WorkspaceError(ValueError):
    """Boundary violation or registry operation failure."""


@dataclass
class Workspace:
    id: str
    name: str
    root: str  # canonical absolute path string
    created_at: int

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "root": self.root,
                "created_at": self.created_at}


_SLUG_RE = re.compile(r"[^a-z0-9]+")
MAX_READ_BYTES = 1024 * 1024


def _slug(name: str) -> str:
    slug = _SLUG_RE.sub("-", name.strip().lower()).strip("-")
    return slug or "workspace"


class WorkspaceManager:
    """Registry + boundary enforcement for project workspaces."""

    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.base_dir / "workspaces.json"
        self._workspaces: dict[str, Workspace] = {}
        self._load()

    # -- persistence ---------------------------------------------------------
    def _load(self) -> None:
        if not self.registry_path.is_file():
            return
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for entry in data.get("workspaces", []) if isinstance(data, dict) else []:
            try:
                ws = Workspace(id=entry["id"], name=entry["name"],
                               root=entry["root"], created_at=int(entry["created_at"]))
            except (KeyError, TypeError, ValueError):
                continue
            self._workspaces[ws.id] = ws

    def _save(self) -> None:
        payload = {"workspaces": [w.to_dict() for w in
                                  sorted(self._workspaces.values(), key=lambda w: w.id)]}
        fd, tmp_name = tempfile.mkstemp(dir=str(self.base_dir), suffix=".tmp")
        try:
            with open(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            Path(tmp_name).replace(self.registry_path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    # -- registry operations ----------------------------------------------------
    def create(self, name: str, root_path: str | Path) -> Workspace:
        name = (name or "").strip()
        if not name:
            raise WorkspaceError("workspace name must be non-empty")
        root = Path(root_path).expanduser()
        if not root.is_absolute():
            root = (Path.cwd() / root)
        try:
            canonical = root.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise WorkspaceError(f"workspace root does not exist or is unresolvable: {root_path}") from exc
        if not canonical.is_dir():
            raise WorkspaceError(f"workspace root is not a directory: {canonical}")
        for existing in self._workspaces.values():
            if existing.name == name:
                raise WorkspaceError(f"workspace name {name!r} already registered ({existing.id})")
            if existing.root == str(canonical):
                raise WorkspaceError(f"workspace root {canonical} already registered as {existing.name!r}")
        base_id = _slug(name)
        ws_id = base_id
        counter = 2
        while ws_id in self._workspaces:
            ws_id = f"{base_id}-{counter}"
            counter += 1
        ws = Workspace(id=ws_id, name=name, root=str(canonical), created_at=int(time.time()))
        self._workspaces[ws_id] = ws
        self._save()
        return ws

    def get(self, workspace_id: str) -> Workspace:
        try:
            return self._workspaces[workspace_id]
        except KeyError:
            raise WorkspaceError(f"unknown workspace: {workspace_id!r}") from None

    def list(self) -> list[Workspace]:
        return sorted(self._workspaces.values(), key=lambda w: w.id)

    def remove(self, workspace_id: str) -> bool:
        """Unregister a workspace. Files on disk are never touched."""
        if workspace_id not in self._workspaces:
            return False
        del self._workspaces[workspace_id]
        self._save()
        return True

    # -- boundary enforcement -----------------------------------------------------
    def resolve_path(self, workspace_id: str, requested: str | Path) -> Path:
        """Resolve `requested` strictly inside the workspace root.

        Relative requests join the root; absolute requests must already
        be under it. Symlinks are followed by resolve(), so a link
        escaping the root is rejected exactly like '..' traversal.
        """
        ws = self.get(workspace_id)
        root = Path(ws.root)
        req = Path(str(requested))
        candidate = req if req.is_absolute() else root / req
        try:
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise WorkspaceError(f"unresolvable path {requested!r}: {exc}") from exc
        if resolved != root and root not in resolved.parents:
            raise WorkspaceError(
                f"path {requested!r} escapes workspace {ws.id!r} root {root}")
        return resolved

    def list_files(self, workspace_id: str, requested: str = "") -> list[dict]:
        target = self.resolve_path(workspace_id, requested or ".")
        if target.is_file():
            return [{"path": target.name, "type": "file", "size": target.stat().st_size}]
        if not target.is_dir():
            raise WorkspaceError(f"no such directory in workspace: {requested!r}")
        out = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name)):
            # Never leak entries whose real location escapes the root.
            try:
                real = child.resolve(strict=False)
            except (OSError, RuntimeError):
                continue
            if not _is_within(real, Path(self.get(workspace_id).root)):
                continue
            out.append({
                "path": child.name,
                "type": "directory" if child.is_dir() else "file",
                "size": child.stat().st_size if child.is_file() else None,
            })
        return out

    def read_file(self, workspace_id: str, requested: str) -> str:
        target = self.resolve_path(workspace_id, requested)
        if not target.is_file():
            raise WorkspaceError(f"not a file in workspace: {requested!r}")
        if target.stat().st_size > MAX_READ_BYTES:
            raise WorkspaceError(
                f"file {requested!r} is {target.stat().st_size} bytes, over the {MAX_READ_BYTES}-byte read cap")
        return target.read_text(encoding="utf-8")

    # -- HTTP-shaped API ------------------------------------------------------------
    def handle(self, method: str, raw_path: str, body: dict | None = None) -> tuple[int, dict]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        parts = [unquote(p) for p in path.split("/") if p]
        method = method.upper()

        def err(status: int, code: str, message: str) -> tuple[int, dict]:
            return status, {"error": {"code": code, "message": message}}

        if parts == ["api", "workspaces"]:
            if method == "GET":
                return 200, {"workspaces": [w.to_dict() for w in self.list()]}
            if method == "POST":
                body = body or {}
                try:
                    ws = self.create(str(body.get("name", "")), str(body.get("path", "")))
                except WorkspaceError as exc:
                    return err(400, "invalid_workspace", str(exc))
                return 201, {"workspace": ws.to_dict()}
            return err(405, "method_not_allowed", f"{method} not allowed on /api/workspaces")

        if len(parts) >= 3 and parts[:2] == ["api", "workspaces"]:
            ws_id = parts[2]
            if len(parts) == 3:
                if method == "GET":
                    try:
                        return 200, {"workspace": self.get(ws_id).to_dict()}
                    except WorkspaceError as exc:
                        return err(404, "not_found", str(exc))
                if method == "DELETE":
                    if self.remove(ws_id):
                        return 200, {"deleted": ws_id}
                    return err(404, "not_found", f"unknown workspace: {ws_id!r}")
                return err(405, "method_not_allowed", f"{method} not allowed on workspace")
            if len(parts) == 4 and parts[3] == "files" and method == "GET":
                try:
                    entries = self.list_files(ws_id, query.get("path", [""])[0])
                except WorkspaceError as exc:
                    return err(403, "boundary_violation", str(exc))
                return 200, {"workspace_id": ws_id, "entries": entries}
            if len(parts) == 4 and parts[3] == "read" and method == "GET":
                rel = query.get("path", [""])[0]
                if not rel:
                    return err(400, "invalid_request", "missing ?path= parameter")
                try:
                    text = self.read_file(ws_id, rel)
                except WorkspaceError as exc:
                    code = "boundary_violation" if "escapes" in str(exc) else "invalid_request"
                    return err(403 if code == "boundary_violation" else 400, code, str(exc))
                except UnicodeDecodeError:
                    return err(400, "invalid_request", f"file is not valid UTF-8 text: {rel!r}")
                return 200, {"workspace_id": ws_id, "path": rel, "content": text}
        return err(404, "not_found", f"no route for {method} {path}")


def _is_within(child: Path, root: Path) -> bool:
    try:
        child.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except (ValueError, OSError, RuntimeError):
        return False


__all__ = [
    "MAX_READ_BYTES",
    "Workspace",
    "WorkspaceError",
    "WorkspaceManager",
]
