"""WHISP-708: one-click Windows installer for Whisper v1.

Orchestrates the WHISP-113 launcher installer into a single
one-click flow:

1. **Preflight** — Python >= 3.10 present, source tree complete,
   enough disk for the install directory.
2. **Install** — delegates launcher/bootstrap/PATH work to
   ``install_whisper_cli.install`` (idempotent, refuses to overwrite
   edited files), then writes its own ``install_whisper_v1.json``
   manifest (versions, hashes, timestamps).
3. **Verify** — executes the installed bootstrap (``--version``) so a
   broken install fails loudly instead of silently.

Modes: default (and ``--dry-run``) prints the plan and writes
nothing; ``--install`` performs it; ``--verify-only`` re-checks an
existing install; ``--uninstall`` removes only manifest-owned files.
The companion ``install_whisper.ps1`` (emitted by
:func:`write_powershell_wrapper`) is the double-click entry point.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 10)
_OWNED_FILES = ("whisper.cmd", "whisper-launcher.py", "whisper-install.json",
                "install_whisper_v1.json")


class InstallerError(RuntimeError):
    pass


def _load_cli_installer():
    path = Path(__file__).with_name("install_whisper_cli.py")
    spec = importlib.util.spec_from_file_location("install_whisper_cli", path)
    if spec is None or spec.loader is None:
        raise InstallerError(f"cannot load installer module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)  # dataclasses need registration
    spec.loader.exec_module(module)
    return module


def parse_python_version(text: str) -> tuple[int, ...]:
    """'Python 3.12.4' -> (3, 12, 4); '' or junk -> ()."""
    cleaned = text.strip().replace("Python ", "", 1)
    parts = []
    for chunk in cleaned.split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def python_ok(version: tuple[int, ...]) -> bool:
    return len(version) >= 2 and version[:2] >= MIN_PYTHON


@dataclass
class InstallReport:
    bin_dir: Path
    dry_run: bool = False
    steps: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    files: list = field(default_factory=list)
    verified_version: str | None = None
    manifest_path: Path | None = None

    @property
    def ok(self) -> bool:
        return all(self.checks.values()) if self.checks else True


def preflight(*, python: str = sys.executable, source_root: Path = ROOT,
              bin_dir: Path | None = None) -> dict[str, bool]:
    exe = Path(python)
    version = parse_python_version(
        subprocess.run([str(exe), "--version"], capture_output=True,
                       text=True, timeout=30).stdout or "")
    checks = {
        "python_found": exe.is_file(),
        "python_version_ok": python_ok(version),
        "source_tree": (Path(source_root) / "whisper_lang" / "cli" / "main.py").is_file()
        and (Path(source_root) / "whisper_lang" / "__init__.py").is_file(),
        "windows_platform": os.name == "nt",
    }
    if bin_dir is not None:
        probe = Path(bin_dir)
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            checks["disk_space_ok"] = shutil.disk_usage(probe).free >= 50 * 1024 * 1024
        except OSError:
            checks["disk_space_ok"] = False
    return checks


def _default_bin_dir() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        raise InstallerError("LOCALAPPDATA is required or specify --bin-dir")
    return Path(local) / "Whisper" / "bin"


def verify_install(binst_dir: Path, *, python: str = sys.executable) -> str | None:
    """Run the installed bootstrap --version; return its first line."""
    bootstrap = Path(binst_dir) / "whisper-launcher.py"
    if not bootstrap.is_file():
        return None
    proc = subprocess.run([python, str(bootstrap), "--version"],
                          capture_output=True, text=True, timeout=60,
                          stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        raise InstallerError(
            f"installed launcher failed verification (rc={proc.returncode}): "
            f"{proc.stderr.strip()[:300]}")
    return (proc.stdout or proc.stderr).strip().splitlines()[0]


def install_v1(bin_dir=None, *, add_to_path: bool = True, dry_run: bool = False,
               source_root: Path = ROOT, python: str = sys.executable) -> InstallReport:
    target = Path(bin_dir).resolve() if bin_dir else _default_bin_dir()
    report = InstallReport(bin_dir=target, dry_run=dry_run)
    report.checks = preflight(python=python, source_root=Path(source_root),
                               bin_dir=target)
    failed = [name for name, ok in report.checks.items() if not ok]
    report.steps.append(f"preflight: {report.checks}")
    if failed:
        raise InstallerError(f"preflight failed for: {', '.join(failed)}")
    if dry_run:
        report.steps.append(f"would install launchers into {target}")
        report.steps.append("would write install_whisper_v1.json manifest")
        report.steps.append("would verify with bootstrap --version")
        return report
    cli = _load_cli_installer()
    installed = cli.install(target, source_root=Path(source_root),
                            python=python, add_to_path=add_to_path)
    report.steps.append(f"installed launcher {installed.launcher}")
    report.files = [installed.launcher.name, installed.bootstrap.name,
                    "whisper-install.json"]
    report.verified_version = verify_install(target, python=python)
    report.steps.append(f"verified: {report.verified_version}")
    manifest = {
        "installer": "install_whisper_v1 (WHISP-708)",
        "installed_at": datetime.now(timezone.utc).isoformat(),
        "source_root": str(Path(source_root).resolve()),
        "python": str(Path(python).resolve()),
        "bin_dir": str(target),
        "path_updated": bool(installed.user_path_updated),
        "verified_version": report.verified_version,
        "files": {name: hashlib.sha256((target / name).read_bytes()).hexdigest()
                  for name in report.files if (target / name).is_file()},
    }
    manifest_path = target / "install_whisper_v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    report.manifest_path = manifest_path
    report.files.append(manifest_path.name)
    return report


def uninstall(bin_dir) -> list[str]:
    """Remove manifest-owned files from bin_dir; returns removed names."""
    target = Path(bin_dir)
    removed = []
    for name in _OWNED_FILES:
        path = target / name
        if path.is_file():
            path.unlink()
            removed.append(name)
    return removed


PS1_TEMPLATE = r"""# install_whisper.ps1 — Whisper v1 one-click installer (WHISP-708).
# Double-click or run:  powershell -ExecutionPolicy Bypass -File install_whisper.ps1
$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot
if (-not $RepoRoot) { $RepoRoot = Get-Location }
$Installer = Join-Path $RepoRoot "scripts\install_whisper_v1.py"
if (-not (Test-Path $Installer)) {
    throw "install_whisper_v1.py not found next to this script (expected $Installer)"
}
$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) { $Python = Get-Command py -ErrorAction SilentlyContinue }
if (-not $Python) { throw "Python 3.10+ not found on PATH; install Python first" }
Write-Host "Installing Whisper v1 with $($Python.Source) ..."
& $Python.Source $Installer --install @args
if ($LASTEXITCODE -ne 0) { throw "Whisper installer failed with exit code $LASTEXITCODE" }
Write-Host "Done. Open a NEW terminal, then run: whisper --version"
"""


def write_powershell_wrapper(dest) -> Path:
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(PS1_TEMPLATE, encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--install", action="store_true", help="perform the install")
    group.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    group.add_argument("--verify-only", action="store_true", help="verify an existing install")
    group.add_argument("--uninstall", action="store_true", help="remove owned install files")
    parser.add_argument("--bin-dir", type=Path, default=None)
    parser.add_argument("--no-path", action="store_true",
                        help="do not update the user PATH during install")
    parser.add_argument("--write-ps1", type=Path, default=None,
                        help="also write the PowerShell one-click wrapper to this path")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    bin_dir = args.bin_dir or _default_bin_dir()
    try:
        if args.uninstall:
            removed = uninstall(bin_dir)
            print(f"removed {len(removed)} file(s) from {bin_dir}: {removed}")
            return 0
        if args.verify_only:
            version = verify_install(bin_dir)
            print(f"verified: {version}" if version else "no install found to verify")
            return 0 if version else 1
        dry_run = not args.install
        report = install_v1(bin_dir, add_to_path=not args.no_path, dry_run=dry_run)
        for step in report.steps:
            print(step)
        if args.write_ps1:
            print(f"wrote {write_powershell_wrapper(args.write_ps1)}")
        print(f"{'(dry run) ' if dry_run else ''}install {'planned' if dry_run else 'complete'}: "
              f"bin_dir={report.bin_dir} ok={report.ok}")
        return 0 if report.ok else 1
    except (InstallerError, RuntimeError, OSError, ValueError) as exc:
        print(f"installer error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
