"""Windows standalone launcher and installer for Whisper APEX (APEX2-115-R2).

plan_install() is a dry run. It returns the list of files that would be
written and refuses unsafe targets before anything touches disk:
- the install prefix must not be a Windows system directory
- the prefix must not be inside the source tree, or the source inside the prefix
- the prefix must not already be a file

install() carries out the plan. It copies the source package, writes
APEX.cmd (which runs the app with `python -I -m apex`, so no user-site or
current-directory module can shadow the app), and writes install.json, a
manifest of every file it created.

uninstall() removes exactly the files listed in install.json, and then only
the directories it emptied. Anything else in the prefix is left alone.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

MANIFEST = "install.json"
LAUNCHER = "APEX.cmd"
PACKAGE_DIR = "apex"

ERR_SYSTEM_DIR = "system_directory"
ERR_OVERLAP = "source_overlap"
ERR_NOT_DIR = "prefix_is_file"
ERR_NO_SOURCE = "no_source"
ERR_BAD_MANIFEST = "bad_manifest"


class InstallError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _norm(p: Path) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def _is_within(child: Path, parent: Path) -> bool:
    c, p = _norm(child), _norm(parent)
    return c == p or c.startswith(p.rstrip(os.sep) + os.sep)


def _system_roots() -> List[Path]:
    roots = []
    for var in ("SystemRoot", "WINDIR", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
        val = os.environ.get(var)
        if val:
            roots.append(Path(val))
    if sys.platform == "win32" and not roots:
        roots.append(Path(r"C:\Windows"))
    return roots


@dataclass(frozen=True)
class PlannedFile:
    source: Optional[Path]
    target: Path


def plan_install(source: Path, prefix: Path) -> List[PlannedFile]:
    source, prefix = Path(source), Path(prefix)
    pkg = source / PACKAGE_DIR
    if not (pkg / "__init__.py").is_file():
        raise InstallError(ERR_NO_SOURCE, f"{pkg} has no __init__.py")
    if prefix.exists() and not prefix.is_dir():
        raise InstallError(ERR_NOT_DIR, f"{prefix} is a file")
    for root in _system_roots():
        if _is_within(prefix, root):
            raise InstallError(ERR_SYSTEM_DIR, f"refusing to install under {root}")
    if _is_within(prefix, source) or _is_within(source, prefix):
        raise InstallError(ERR_OVERLAP, "prefix and source must not overlap")

    plan = []
    for f in sorted(pkg.rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            rel = f.relative_to(source)
            plan.append(PlannedFile(source=f, target=prefix / rel))
    plan.append(PlannedFile(source=None, target=prefix / LAUNCHER))
    plan.append(PlannedFile(source=None, target=prefix / MANIFEST))
    return plan


def _launch_code(prefix: Path) -> str:
    """Code run by `python -I -c`. -I ignores cwd and PYTHONPATH, so the install prefix
    is put at the front of sys.path explicitly. Otherwise an unrelated `apex` package
    in site-packages would be imported instead of this install."""
    return (
        f"import sys; sys.path.insert(0, r'{prefix}'); import runpy; "
        f"runpy.run_module('{PACKAGE_DIR}', run_name='__main__', alter_sys=True)"
    )


def launcher_text(prefix: Path, python: Optional[str] = None) -> str:
    interp = python or sys.executable
    return (
        "@echo off\r\n"
        "setlocal\r\n"
        f'set "APEX_HOME={prefix}"\r\n'
        f'"{interp}" -I -c "{_launch_code(prefix)}" %*\r\n'
        "endlocal\r\n"
    )


def install(source: Path, prefix: Path, python: Optional[str] = None) -> List[str]:
    """Install the package. Returns the relative paths written, in order."""
    source, prefix = Path(source), Path(prefix)
    plan = plan_install(source, prefix)
    prefix.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    for item in plan:
        rel = item.target.relative_to(prefix).as_posix()
        if item.source is None:
            continue
        item.target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item.source, item.target)
        written.append(rel)
    (prefix / LAUNCHER).write_text(launcher_text(prefix, python), encoding="utf-8")
    written.append(LAUNCHER)
    manifest = {"files": written, "package": PACKAGE_DIR, "version": 2}
    (prefix / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return written


def _safe_rel(rel: str) -> bool:
    p = Path(rel)
    return not p.is_absolute() and ".." not in p.parts and rel not in ("", ".")


def uninstall(prefix: Path) -> List[str]:
    """Remove only files listed in the manifest. Returns the paths removed."""
    prefix = Path(prefix)
    manifest_path = prefix / MANIFEST
    if not manifest_path.is_file():
        raise InstallError(ERR_BAD_MANIFEST, "no install.json: nothing installed here")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest["files"]
    except (ValueError, KeyError, TypeError) as exc:
        raise InstallError(ERR_BAD_MANIFEST, f"unreadable manifest: {exc}") from exc
    removed: List[str] = []
    for rel in files:
        if not isinstance(rel, str) or not _safe_rel(rel):
            raise InstallError(ERR_BAD_MANIFEST, f"unsafe path in manifest: {rel!r}")
        target = prefix / rel
        if target.is_file():
            target.unlink()
            removed.append(rel)
    dirs = sorted({p.parent for p in (prefix / r for r in files)}, key=lambda p: len(p.parts), reverse=True)
    for d in dirs:
        while _is_within(d, prefix) and _norm(d) != _norm(prefix):
            try:
                d.rmdir()
            except OSError:
                break
            d = d.parent
    return removed


def launch_command(prefix: Path) -> List[str]:
    """The argv the launcher runs (without user arguments). Used by tests and shortcuts."""
    prefix = Path(prefix)
    text = (prefix / LAUNCHER).read_text(encoding="utf-8")
    line = next(l for l in text.splitlines() if " -I -c " in l)
    interp = line.split('"')[1]
    return [interp, "-I", "-c", _launch_code(prefix)]


def main() -> int:
    """Run the APEX2-115-R2 suite and print the pass token only after pytest succeeds."""
    import subprocess

    suite = Path(__file__).resolve().parents[2] / "tests" / "test_apex2_115_launcher.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("APEX2-115-R2 PASS: Windows launcher and installer verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
