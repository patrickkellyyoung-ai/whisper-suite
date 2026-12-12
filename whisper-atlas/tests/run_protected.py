#!/usr/bin/env python3
"""Protected acceptance test runner wrapper for Whisper ATLAS (ATLAS-012).

Purpose
-------
One command that proves the project is healthy and emits a tamper-evident
verification report. It executes three independent gates:

  1. pytest   - the Python control-plane tests under ``--tests-dir``.
  2. cargo    - ``cargo test`` for the Rust workspace under ``--project-root``.
  3. anticheat- the swarm ``mutation_anticheat.scan_file`` AST scan over every
                ``test_*.py`` file (tautologies, zero-assertion tests, stubs).

The result is written as a sealed JSON report. The seal is the SHA-256 of the
canonical (sorted-key, compact) JSON of the report body, so any later edit of
the body no longer matches ``seal.sha256``; ``verify_report`` checks this.

Exit status
-----------
  0  every enabled gate passed
  1  at least one gate failed (a deliberately failing test therefore gives a
     non-zero exit code - this is the acceptance criterion)
  2  the wrapper itself was misconfigured (bad paths, unreadable anticheat)

A gate that collects zero tests is a FAILURE, never a pass: an empty suite is
not evidence. ``--skip-cargo`` / ``--skip-anticheat`` are recorded in the
report as ``skipped`` so a skipped gate can never masquerade as a pass.

Usage
-----
  python tests/run_protected.py [--project-root DIR] [--tests-dir DIR]
         [--report FILE] [--anticheat FILE] [--skip-cargo]
         [--skip-anticheat] [--exclude NAME ...] [--timeout SECONDS]
  python tests/run_protected.py --verify REPORT.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_PROJECT_ROOT = HERE.parent
ANTICHEAT_ENV = "ATLAS_ANTICHEAT"


def find_anticheat() -> Path:
    """Locate mutation_anticheat.py: $ATLAS_ANTICHEAT, then a swarm_agora sibling
    of any ancestor of this file, then ~/Desktop/Projects/swarm_agora."""
    env = os.environ.get(ANTICHEAT_ENV)
    if env:
        return Path(env)
    for parent in HERE.parents:
        cand = parent / "swarm_agora" / "mutation_anticheat.py"
        if cand.is_file():
            return cand
    return Path.home() / "Desktop" / "Projects" / "swarm_agora" / "mutation_anticheat.py"


DEFAULT_ANTICHEAT = find_anticheat()
SCHEMA = "atlas.protected_report/1"
TAIL_CHARS = 1500

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_CONFIG = 2


def _tail(text: str, limit: int = TAIL_CHARS) -> str:
    text = text or ""
    return text if len(text) <= limit else text[-limit:]


def canonical(body: dict[str, Any]) -> bytes:
    """Canonical byte form of a report body used for sealing."""
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def seal_body(body: dict[str, Any]) -> dict[str, str]:
    return {"algo": "sha256", "sha256": hashlib.sha256(canonical(body)).hexdigest()}


def verify_report(report: dict[str, Any]) -> tuple[bool, str]:
    """Return (ok, reason) for a previously written sealed report."""
    if not isinstance(report, dict) or "body" not in report or "seal" not in report:
        return False, "missing body or seal"
    seal = report["seal"]
    if not isinstance(seal, dict) or seal.get("algo") != "sha256":
        return False, "unsupported seal algorithm"
    expected = seal_body(report["body"])["sha256"]
    if expected != seal.get("sha256"):
        return False, "seal mismatch (report body was modified)"
    return True, "seal ok"


# --------------------------------------------------------------------------- gates
def run_pytest(project_root: Path, tests_dir: Path, exclude: list[str], timeout: int) -> dict[str, Any]:
    cmd = [sys.executable, "-m", "pytest", str(tests_dir), "-q", "-p", "no:cacheprovider", "--color=no"]
    for name in exclude:
        cmd += ["--ignore", str(tests_dir / name)]
    try:
        proc = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True,
                              timeout=timeout, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else exc.stdout) or ""
        return {"gate": "pytest", "status": "fail", "ok": False, "returncode": None,
                "reason": f"timed out after {timeout}s", "cmd": cmd, "output_tail": _tail(out)}
    out = (proc.stdout or "") + (proc.stderr or "")
    passed = _count(out, "passed")
    failed = _count(out, "failed") + _count(out, "error")
    ok = proc.returncode == 0 and passed > 0 and failed == 0
    reason = "ok" if ok else (
        "no tests were collected" if proc.returncode == 5 or passed == 0 and proc.returncode == 0
        else f"pytest exit {proc.returncode}")
    return {"gate": "pytest", "status": "pass" if ok else "fail", "ok": ok, "returncode": proc.returncode,
            "passed": passed, "failed": failed, "reason": reason, "cmd": cmd, "output_tail": _tail(out)}


def _count(text: str, word: str) -> int:
    m = re.findall(r"(\d+) " + word, text)
    return int(m[-1]) if m else 0


def run_cargo(project_root: Path, timeout: int) -> dict[str, Any]:
    cargo = shutil.which("cargo")
    cmd = ["cargo", "test", "--manifest-path", str(project_root / "Cargo.toml"), "--color", "never"]
    if cargo is None:
        return {"gate": "cargo", "status": "fail", "ok": False, "returncode": None,
                "reason": "cargo not found on PATH", "cmd": cmd, "output_tail": ""}
    if not (project_root / "Cargo.toml").is_file():
        return {"gate": "cargo", "status": "fail", "ok": False, "returncode": None,
                "reason": f"no Cargo.toml in {project_root}", "cmd": cmd, "output_tail": ""}
    cmd[0] = cargo
    try:
        proc = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True,
                              timeout=timeout, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"gate": "cargo", "status": "fail", "ok": False, "returncode": None,
                "reason": f"timed out after {timeout}s", "cmd": cmd, "output_tail": ""}
    out = (proc.stdout or "") + (proc.stderr or "")
    ran = sum(int(n) for n in re.findall(r"test result: \w+\. (\d+) passed", out))
    bad = sum(int(n) for n in re.findall(r"(\d+) failed", out))
    ok = proc.returncode == 0 and ran > 0 and bad == 0
    reason = "ok" if ok else ("no rust tests ran" if proc.returncode == 0 and ran == 0
                              else f"cargo exit {proc.returncode}")
    return {"gate": "cargo", "status": "pass" if ok else "fail", "ok": ok, "returncode": proc.returncode,
            "passed": ran, "failed": bad, "reason": reason, "cmd": cmd, "output_tail": _tail(out)}


def _load_anticheat(path: Path):
    spec = importlib.util.spec_from_file_location("_protected_anticheat", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "scan_file"):
        raise ImportError("anticheat module has no scan_file")
    return mod


def run_anticheat(tests_dir: Path, anticheat: Path, exclude: list[str]) -> dict[str, Any]:
    cmd = ["mutation_anticheat.scan_file", str(tests_dir / "test_*.py")]
    try:
        mod = _load_anticheat(anticheat)
    except Exception as exc:  # noqa: BLE001 - reported verbatim, never swallowed
        return {"gate": "anticheat", "status": "error", "ok": False, "reason": f"cannot load anticheat: {exc}",
                "cmd": cmd, "files": []}
    files = sorted(p for p in tests_dir.glob("test_*.py") if p.name not in exclude)
    results = []
    for p in files:
        res = mod.scan_file(p)
        results.append({"file": p.name, "verdict": res.get("verdict"), "ok": bool(res.get("ok")),
                        "findings": res.get("findings", [])[:10]})
    bad = [r for r in results if str(r["verdict"]).startswith("FAIL")]
    ok = bool(results) and not bad
    reason = "ok" if ok else ("no test files to scan" if not results
                              else f"{len(bad)} file(s) failed the anti-cheat scan")
    return {"gate": "anticheat", "status": "pass" if ok else "fail", "ok": ok, "reason": reason,
            "cmd": cmd, "scanned": len(results), "failed_files": [r["file"] for r in bad], "files": results}


def skipped(gate: str) -> dict[str, Any]:
    return {"gate": gate, "status": "skipped", "ok": True, "reason": "skipped by flag"}


# --------------------------------------------------------------------------- driver
def build_report(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.project_root).resolve()
    tests = Path(args.tests_dir).resolve() if args.tests_dir else root / "tests"
    exclude = list(args.exclude)
    gates = [run_pytest(root, tests, exclude, args.timeout)]
    gates.append(skipped("cargo") if args.skip_cargo else run_cargo(root, args.timeout))
    gates.append(skipped("anticheat") if args.skip_anticheat
                 else run_anticheat(tests, Path(args.anticheat).resolve(), exclude))
    overall = all(g["ok"] for g in gates)
    body = {
        "schema": SCHEMA,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "project_root": str(root),
        "tests_dir": str(tests),
        "python": sys.version.split()[0],
        "gates": gates,
        "skipped_gates": [g["gate"] for g in gates if g["status"] == "skipped"],
        "overall_ok": overall,
    }
    return {"body": body, "seal": seal_body(body)}


def write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Protected acceptance test runner (pytest + cargo + anticheat).")
    ap.add_argument("--project-root", default=str(DEFAULT_PROJECT_ROOT))
    ap.add_argument("--tests-dir", default=None, help="default: <project-root>/tests")
    ap.add_argument("--report", default=None, help="default: <project-root>/tests/protected_report.json")
    ap.add_argument("--anticheat", default=str(DEFAULT_ANTICHEAT))
    ap.add_argument("--skip-cargo", action="store_true")
    ap.add_argument("--skip-anticheat", action="store_true")
    ap.add_argument("--exclude", action="append", default=None,
                    help="test file name to leave out of pytest and the scan (repeatable)")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--verify", metavar="REPORT", default=None, help="verify a sealed report and exit")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    if args.verify:
        try:
            report = json.loads(Path(args.verify).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"VERIFY_FAIL cannot read report: {exc}")
            return EXIT_CONFIG
        ok, why = verify_report(report)
        print(("VERIFY_OK " if ok else "VERIFY_FAIL ") + why)
        return EXIT_OK if ok else EXIT_FAIL
    if args.exclude is None:
        args.exclude = ["test_run_protected.py"]
    root = Path(args.project_root)
    tests = Path(args.tests_dir) if args.tests_dir else root / "tests"
    if not root.is_dir() or not tests.is_dir():
        print(f"CONFIG_ERROR project-root or tests-dir missing: {root} / {tests}")
        return EXIT_CONFIG
    report = build_report(args)
    out = Path(args.report) if args.report else tests / "protected_report.json"
    write_report(report, out)
    for g in report["body"]["gates"]:
        print(f"[{g['status'].upper():7}] {g['gate']}: {g.get('reason', '')}")
    print(f"report: {out}  seal: {report['seal']['sha256'][:16]}")
    print("PROTECTED_OK" if report["body"]["overall_ok"] else "PROTECTED_FAIL")
    return EXIT_OK if report["body"]["overall_ok"] else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
