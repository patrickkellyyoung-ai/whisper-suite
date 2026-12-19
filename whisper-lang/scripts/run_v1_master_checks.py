"""WHISP-717: all-crates `cargo test --release` & Python `pytest` master runner.

One command for the full v1.0.0 verification matrix:

    python scripts/run_v1_master_checks.py            # cargo + full pytest
    python scripts/run_v1_master_checks.py --quick    # cargo skipped, smoke tests
    python scripts/run_v1_master_checks.py --dry-run  # print commands, run nothing

Both legs always run (a cargo failure never hides pytest results and
vice versa); exit code is 0 only when every enabled leg passes. A
machine-readable JSON report (per-leg status, parsed pass/fail
counts, durations) is written with ``--json-out``. Missing toolchains
are reported as unavailable legs, not tracebacks.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUICK_TARGETS = ("tests/test_whisp_101_cli.py", "tests/v02/test_whisp_300_datetime.py")

_PYTEST_COUNTS_RE = re.compile(
    r"(?P<failed>\d+) failed|(?P<passed>\d+) passed|"
    r"(?P<errors>\d+) errors?|(?P<skipped>\d+) skipped")
_CARGO_RESULT_RE = re.compile(
    r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed")


@dataclass
class LegResult:
    name: str
    command: list
    returncode: int | None
    duration_s: float
    status: str  # ok | failed | unavailable | skipped | dry-run
    summary: dict = field(default_factory=dict)
    tail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def discover_crates(root: Path = ROOT) -> list[Path]:
    """Workspace member crate dirs from Cargo.toml (tomllib), root first."""
    import tomllib

    manifest = root / "Cargo.toml"
    crates: list[Path] = []
    if manifest.is_file():
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        workspace = data.get("workspace") or {}
        members = workspace.get("members") or []
        if not members and data.get("package"):
            members = ["."]
        for member in members:
            crate = (root / member).resolve()
            if (crate / "Cargo.toml").is_file():
                crates.append(crate)
    for candidate in sorted(root.glob("*/Cargo.toml")):
        if candidate.parent.resolve() not in crates:
            crates.append(candidate.parent.resolve())
    return crates


def cargo_command(root: Path = ROOT, *, release: bool = True) -> list[str]:
    cargo = shutil.which("cargo")
    cmd = [cargo or "cargo", "test", "--manifest-path", str(root / "Cargo.toml")]
    if release:
        cmd.append("--release")
    return cmd


def python_command(root: Path = ROOT, targets=None, *, quick: bool = False) -> list[str]:
    if targets:
        chosen = [str(p) for p in targets]
    elif quick:
        chosen = list(QUICK_TARGETS)
    else:
        chosen = ["tests"]
    return [sys.executable, "-m", "pytest", *chosen, "-q", "--tb=short",
            "-p", "no:cacheprovider"]


def parse_pytest_summary(text: str) -> dict:
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    for match in _PYTEST_COUNTS_RE.finditer(text):
        for kind in counts:
            if match.group(kind) is not None:
                counts[kind] = int(match.group(kind))
    return counts


def parse_cargo_summary(text: str) -> dict:
    passed = failed = 0
    for match in _CARGO_RESULT_RE.finditer(text):
        passed += int(match.group(2))
        failed += int(match.group(3))
    return {"passed": passed, "failed": failed}


def _run_leg(name: str, command: list[str], *, cwd: Path, timeout: int,
             dry_run: bool, parse) -> LegResult:
    if dry_run:
        return LegResult(name, command, None, 0.0, "dry-run")
    if shutil.which(command[0]) is None and not Path(command[0]).is_file():
        return LegResult(name, command, None, 0.0, "unavailable",
                         tail=f"{command[0]} not found")
    start = time.perf_counter()
    try:
        proc = subprocess.run(command, cwd=str(cwd), capture_output=True,
                              text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
        duration = time.perf_counter() - start
        output = (proc.stdout or "") + (proc.stderr or "")
        return LegResult(name, command, proc.returncode, round(duration, 2),
                         "ok" if proc.returncode == 0 else "failed",
                         summary=parse(output),
                         tail="\n".join(output.splitlines()[-5:]))
    except subprocess.TimeoutExpired:
        return LegResult(name, command, None, round(time.perf_counter() - start, 2),
                         "failed", tail=f"timed out after {timeout}s")


def run_master(*, root: Path = ROOT, dry_run: bool = False, quick: bool = False,
               skip_cargo: bool = False, skip_python: bool = False,
               python_targets=None, timeout: int = 3600) -> dict:
    started = datetime.now(timezone.utc).isoformat()
    legs: list[LegResult] = []
    if not skip_cargo:
        legs.append(_run_leg("cargo", cargo_command(root), cwd=root,
                             timeout=timeout, dry_run=dry_run,
                             parse=parse_cargo_summary))
    else:
        legs.append(LegResult("cargo", cargo_command(root), None, 0.0, "skipped"))
    if not skip_python:
        legs.append(_run_leg("pytest", python_command(root, python_targets, quick=quick),
                             cwd=root, timeout=timeout, dry_run=dry_run,
                             parse=parse_pytest_summary))
    else:
        legs.append(LegResult("pytest", python_command(root, python_targets, quick=quick),
                              None, 0.0, "skipped"))
    enabled = [leg for leg in legs if leg.status != "skipped"]
    overall_ok = all(leg.ok for leg in enabled) if not dry_run else True
    return {
        "started_at": started,
        "root": str(root),
        "crates": [str(c.relative_to(root)) if c.is_relative_to(root) else str(c)
                   for c in discover_crates(root)],
        "legs": {leg.name: {"status": leg.status, "returncode": leg.returncode,
                            "duration_s": leg.duration_s, "command": leg.command,
                            "summary": leg.summary, "tail": leg.tail}
                 for leg in legs},
        "overall_ok": overall_ok,
        "dry_run": dry_run,
    }


def format_report(report: dict) -> str:
    lines = [f"master checks ({'dry-run' if report['dry_run'] else 'live'}) "
             f"crates={report['crates']}"]
    for name, leg in report["legs"].items():
        summary = leg["summary"] or {}
        bits = " ".join(f"{k}={v}" for k, v in summary.items())
        lines.append(f"  {name:<8} {leg['status']:<11} {leg['duration_s']}s {bits}")
    lines.append(f"overall_ok={report['overall_ok']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print planned commands only")
    parser.add_argument("--quick", action="store_true", help="pytest smoke targets only")
    parser.add_argument("--skip-cargo", action="store_true")
    parser.add_argument("--skip-python", action="store_true")
    parser.add_argument("--python-target", action="append", default=[],
                        help="pytest target path (repeatable)")
    parser.add_argument("--timeout", type=int, default=3600, help="per-leg timeout seconds")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    report = run_master(root=args.root, dry_run=args.dry_run, quick=args.quick,
                        skip_cargo=args.skip_cargo, skip_python=args.skip_python,
                        python_targets=args.python_target or None,
                        timeout=args.timeout)
    print(format_report(report))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"report written to {args.json_out}")
    if report["dry_run"]:
        print("WHISP-717 PASS (dry-run)")
        return 0
    print("WHISP-717 PASS" if report["overall_ok"] else "WHISP-717 FAIL")
    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
