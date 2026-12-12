"""ATLAS-174: install the ``atlas`` command (``atlas.cmd``) onto the user PATH, cleanly.

    python scripts/install_atlas_cli.py                 # no args: run the self-test (touches nothing real)
    python scripts/install_atlas_cli.py --install       # write the shim + add its folder to the USER PATH
    python scripts/install_atlas_cli.py --install --no-path     # write the shim only
    python scripts/install_atlas_cli.py --uninstall     # remove shim and PATH entry
    python scripts/install_atlas_cli.py --status
    options: --dir DIR (default %LOCALAPPDATA%\\Whisper\\Atlas\\bin)  --dry-run  --force

What "cleanly" means here
  * User scope only (HKCU\\Environment\\Path): no admin rights, machine PATH untouched.
  * Idempotent: installing twice changes nothing; PATH never gets duplicate entries
    (compared case-insensitively, ignoring trailing slashes and %VARS%).
  * Registry value type is preserved (REG_EXPAND_SZ stays REG_EXPAND_SZ) and an
    unreadable/odd Path value aborts rather than being overwritten.
  * The shim is written atomically, carries a marker line, and a foreign ``atlas.cmd`` is
    never overwritten (or removed) without ``--force``.
  * Uninstall removes exactly what install added, and the folder only if it is empty.
  * Nothing about the models is touched: the shim only launches ``python -m atlas``.

New terminals pick up the PATH change; a WM_SETTINGCHANGE broadcast is sent so Explorer-
launched shells refresh too.  The shim pins the absolute interpreter and repo root that were
used at install time, so ``atlas`` works from any directory in any prompt.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
MARKER = "rem WHISPER-ATLAS-CLI-SHIM v1"
SHIM_NAME = "atlas.cmd"
PASS_TOKEN = "ATLAS_174_INSTALL_PASS"


class InstallError(Exception):
    pass


# ------------------------------------------------------------------ PATH value logic (pure)
def _key(entry: str) -> str:
    e = os.path.expandvars(entry.strip().strip('"'))
    return os.path.normcase(os.path.normpath(e)) if e else ""


def split_path(value: str) -> list:
    return [p for p in value.split(";") if p.strip()]


def path_contains(value: str, entry: str) -> bool:
    k = _key(entry)
    return bool(k) and any(_key(p) == k for p in split_path(value))


def add_to_path(value: str, entry: str) -> str:
    if path_contains(value, entry):
        return value
    parts = split_path(value)
    parts.append(entry)
    return ";".join(parts)


def remove_from_path(value: str, entry: str) -> str:
    k = _key(entry)
    return ";".join(p for p in split_path(value) if _key(p) != k)


# ------------------------------------------------------------------ PATH stores
class MemoryPathStore:
    def __init__(self, value: str = ""):
        self.value = value
        self.writes = 0

    def get(self) -> str:
        return self.value

    def set(self, value: str) -> None:
        self.value = value
        self.writes += 1


class RegistryPathStore:
    """User PATH in HKCU\\Environment.  ``name`` is injectable so tests can use a scratch value."""

    def __init__(self, name: str = "Path", broadcast: bool = True):
        import winreg
        self._winreg = winreg
        self.name = name
        self.broadcast = broadcast

    def _open(self, access):
        return self._winreg.OpenKey(self._winreg.HKEY_CURRENT_USER, "Environment", 0, access)

    def get(self) -> str:
        w = self._winreg
        with self._open(w.KEY_READ) as key:
            try:
                value, typ = w.QueryValueEx(key, self.name)
            except FileNotFoundError:
                return ""
        if typ not in (w.REG_SZ, w.REG_EXPAND_SZ) or not isinstance(value, str):
            raise InstallError(f"HKCU\\Environment\\{self.name} has unexpected registry type {typ}; refusing to touch it")
        return value

    def _type(self) -> int:
        w = self._winreg
        with self._open(w.KEY_READ) as key:
            try:
                return w.QueryValueEx(key, self.name)[1]
            except FileNotFoundError:
                return w.REG_EXPAND_SZ

    def set(self, value: str) -> None:
        w = self._winreg
        typ = self._type()
        with self._open(w.KEY_SET_VALUE) as key:
            w.SetValueEx(key, self.name, 0, typ, value)
        if self.broadcast:
            _broadcast_env_change()

    def delete(self) -> None:
        w = self._winreg
        with self._open(w.KEY_SET_VALUE) as key:
            try:
                w.DeleteValue(key, self.name)
            except FileNotFoundError:
                pass


def _broadcast_env_change() -> None:
    try:
        import ctypes
        res = ctypes.c_ulong()
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 0x0002, 2000, ctypes.byref(res))
    except Exception:  # noqa: BLE001 - a missed broadcast only delays refresh of open shells
        pass


# ------------------------------------------------------------------ shim
def default_bin_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "Whisper" / "Atlas" / "bin"


def _batch_quote(s: str) -> str:
    if any(c in s for c in '"\r\n'):
        raise InstallError(f"path contains characters that cannot be quoted safely in a .cmd file: {s!r}")
    return s.replace("%", "%%")


def build_shim(python_exe: str, repo_root: str) -> str:
    return (
        "@echo off\r\n"
        f"{MARKER}\r\n"
        "rem Generated by scripts/install_atlas_cli.py - safe to delete or re-generate.\r\n"
        "setlocal\r\n"
        f'set "PYTHONPATH={_batch_quote(str(repo_root))};%PYTHONPATH%"\r\n'
        f'"{_batch_quote(str(python_exe))}" -m atlas %*\r\n'
        "exit /b %ERRORLEVEL%\r\n"
    )


def is_our_shim(path: Path) -> bool:
    try:
        return MARKER in path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


@dataclass
class Result:
    shim_path: str
    actions: list = field(default_factory=list)
    shim_written: bool = False
    path_changed: bool = False
    dry_run: bool = False


def install(bin_dir, *, python_exe: Optional[str] = None, repo_root: Optional[str] = None,
            path_store=None, dry_run: bool = False, force: bool = False) -> Result:
    bin_dir = Path(bin_dir)
    shim = bin_dir / SHIM_NAME
    py = python_exe or sys.executable
    root = repo_root or str(REPO_ROOT)
    if not (Path(root) / "atlas" / "__main__.py").is_file():
        raise InstallError(f"{root} does not contain atlas/__main__.py")
    if not Path(py).is_file():
        raise InstallError(f"python interpreter not found: {py}")
    content = build_shim(py, root)
    res = Result(str(shim), dry_run=dry_run)

    if shim.exists() and not is_our_shim(shim) and not force:
        raise InstallError(f"{shim} exists and was not created by this installer; use --force to replace it")
    current = shim.read_bytes().decode("utf-8", "replace") if shim.exists() else None
    if current == content:
        res.actions.append(f"shim already up to date: {shim}")
    else:
        res.actions.append(("would write" if dry_run else "wrote") + f" shim: {shim}")
        res.shim_written = True
        if not dry_run:
            bin_dir.mkdir(parents=True, exist_ok=True)
            tmp = bin_dir / (SHIM_NAME + ".tmp")
            tmp.write_bytes(content.encode("utf-8"))
            os.replace(tmp, shim)

    if path_store is not None:
        value = path_store.get()
        if path_contains(value, str(bin_dir)):
            res.actions.append("PATH already contains the install folder")
        else:
            res.actions.append(("would add" if dry_run else "added") + f" to user PATH: {bin_dir}")
            res.path_changed = True
            if not dry_run:
                path_store.set(add_to_path(value, str(bin_dir)))
    return res


def uninstall(bin_dir, *, path_store=None, dry_run: bool = False, force: bool = False) -> Result:
    bin_dir = Path(bin_dir)
    shim = bin_dir / SHIM_NAME
    res = Result(str(shim), dry_run=dry_run)
    if shim.exists():
        if not is_our_shim(shim) and not force:
            raise InstallError(f"{shim} was not created by this installer; use --force to remove it")
        res.actions.append(("would remove" if dry_run else "removed") + f" shim: {shim}")
        res.shim_written = True
        if not dry_run:
            shim.unlink()
    else:
        res.actions.append("no shim to remove")
    if path_store is not None:
        value = path_store.get()
        if path_contains(value, str(bin_dir)):
            res.actions.append(("would remove" if dry_run else "removed") + f" from user PATH: {bin_dir}")
            res.path_changed = True
            if not dry_run:
                path_store.set(remove_from_path(value, str(bin_dir)))
    if not dry_run and bin_dir.is_dir() and not any(bin_dir.iterdir()):
        bin_dir.rmdir()
        res.actions.append(f"removed empty folder: {bin_dir}")
    return res


def run_shim(shim, *args, cwd=None, path_prepend: Optional[str] = None, timeout: int = 60):
    """Actually launch the installed command the way a prompt would (via cmd.exe)."""
    env = dict(os.environ)
    if path_prepend:
        env["PATH"] = path_prepend + os.pathsep + env.get("PATH", "")
    return subprocess.run(["cmd", "/c", str(shim), *args], capture_output=True, text=True,
                          cwd=cwd, env=env, timeout=timeout)


# ------------------------------------------------------------------ CLI
def _selftest() -> int:
    import shutil
    tmp = Path(tempfile.mkdtemp(prefix="atlas174_"))
    try:
        bin_dir = tmp / "bin with space" / "atlas"
        store = MemoryPathStore(r"C:\Windows;C:\Tools")
        r1 = install(bin_dir, path_store=store)
        r2 = install(bin_dir, path_store=store)
        print("install  :", "; ".join(r1.actions))
        print("reinstall:", "; ".join(r2.actions))
        assert r1.shim_written and r1.path_changed and not r2.shim_written and not r2.path_changed
        assert store.value.count(str(bin_dir)) == 1 and store.writes == 1
        elsewhere = tmp / "some other dir"
        elsewhere.mkdir()
        # run it by bare name "atlas" with only the install folder added to PATH, from another cwd
        env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
        out = subprocess.run("atlas --help", shell=True, capture_output=True, text=True, cwd=elsewhere, env=env)
        print("atlas --help ->", out.stdout.splitlines()[0] if out.stdout else out.stderr.strip())
        assert out.returncode == 0 and "usage: atlas" in out.stdout, out
        ver = subprocess.run("atlas --version", shell=True, capture_output=True, text=True, cwd=elsewhere, env=env)
        assert ver.returncode == 0 and ver.stdout.startswith("atlas "), ver
        u = uninstall(bin_dir, path_store=store)
        print("uninstall:", "; ".join(u.actions))
        assert store.value == r"C:\Windows;C:\Tools" and not bin_dir.exists()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(PASS_TOKEN)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Install/uninstall the ATLAS command (atlas.cmd)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--install", action="store_true")
    g.add_argument("--uninstall", action="store_true")
    g.add_argument("--status", action="store_true")
    ap.add_argument("--dir", default=None)
    ap.add_argument("--no-path", action="store_true", help="do not touch the user PATH")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ns = ap.parse_args(argv)
    if not (ns.install or ns.uninstall or ns.status):
        return _selftest()
    bin_dir = Path(ns.dir) if ns.dir else default_bin_dir()
    store = None if ns.no_path else RegistryPathStore()
    try:
        if ns.status:
            shim = bin_dir / SHIM_NAME
            print(f"folder   : {bin_dir}")
            print(f"shim     : {'installed (ours)' if shim.exists() and is_our_shim(shim) else 'foreign file' if shim.exists() else 'absent'}")
            print(f"user PATH: {'contains folder' if store and path_contains(store.get(), str(bin_dir)) else 'does not contain folder'}")
            return 0
        res = (install if ns.install else uninstall)(bin_dir, path_store=store, dry_run=ns.dry_run, force=ns.force)
    except InstallError as exc:
        print(f"install_atlas_cli: {exc}", file=sys.stderr)
        return 1
    for a in res.actions:
        print(a)
    if ns.install and not ns.dry_run:
        print("open a NEW terminal, then run: atlas --help")
    return 0


if __name__ == "__main__":
    sys.exit(main())
