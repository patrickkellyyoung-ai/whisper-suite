"""Directory operations tool respecting authorized workspace roots."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Iterable, List


class WorkspaceBoundaryError(PermissionError):
    """Raised when a directory operation targets a path outside authorized workspace roots."""


def resolve_in_workspace(path: str | Path, workspace_roots: Iterable[str | Path]) -> Path:
    """Resolve `path` and verify it resides inside at least one authorized workspace root."""
    roots = [Path(r).resolve() for r in workspace_roots]
    if not roots:
        raise WorkspaceBoundaryError("No authorized workspace roots configured")
    target = Path(path).resolve()
    for root in roots:
        try:
            target.relative_to(root)
            return target
        except ValueError:
            continue
    raise WorkspaceBoundaryError(f"Path '{target}' is outside authorized workspace roots")


def list_dir(path: str | Path, workspace_roots: Iterable[str | Path]) -> List[str]:
    """List entries in an authorized directory."""
    target = resolve_in_workspace(path, workspace_roots)
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {target}")
    return sorted(p.name for p in target.iterdir())


def glob_search(
    root: str | Path,
    pattern: str,
    workspace_roots: Iterable[str | Path],
) -> List[str]:
    """Glob-search inside an authorized directory, filtering out any symlink escapes."""
    target = resolve_in_workspace(root, workspace_roots)
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {target}")
    results: List[str] = []
    for match in sorted(target.glob(pattern)):
        try:
            resolved = resolve_in_workspace(match, workspace_roots)
            results.append(str(resolved))
        except WorkspaceBoundaryError:
            continue
    return results


def create_dir(
    path: str | Path,
    workspace_roots: Iterable[str | Path],
    exist_ok: bool = True,
) -> str:
    """Create an authorized directory."""
    target = resolve_in_workspace(path, workspace_roots)
    target.mkdir(parents=True, exist_ok=exist_ok)
    return str(target)


def rename_dir(
    src: str | Path,
    dst: str | Path,
    workspace_roots: Iterable[str | Path],
) -> str:
    """Rename or move an authorized directory within workspace roots."""
    src_p = resolve_in_workspace(src, workspace_roots)
    dst_p = resolve_in_workspace(dst, workspace_roots)
    if not src_p.is_dir():
        raise NotADirectoryError(f"Source is not a directory: {src_p}")
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src_p, dst_p)
    return str(dst_p)


def remove_dir(
    path: str | Path,
    workspace_roots: Iterable[str | Path],
    recursive: bool = False,
) -> bool:
    """Remove an authorized directory (empty by default, or recursive=True)."""
    target = resolve_in_workspace(path, workspace_roots)
    roots = [Path(r).resolve() for r in workspace_roots]
    if target in roots:
        raise WorkspaceBoundaryError("Refusing to remove a workspace root itself")
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {target}")
    if recursive:
        shutil.rmtree(target)
    else:
        target.rmdir()
    return True
