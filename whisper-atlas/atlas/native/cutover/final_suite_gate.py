"""Strict final release gate for Whisper ATLAS Python and Rust suites.

The gate executes the complete pytest tree, repeats allocator-sensitive GPU
cleanup tests in a fresh process, and runs the Rust workspace. Every command is
recorded in a JSON report. Any failed or skipped pytest case fails the gate;
the runner never edits tests or treats missing hardware as a pass.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
SCHEMA = "atlas.final-suite/1"


def _tail(text: str, limit: int = 6000) -> str:
    return text[-limit:]


def _run(command: list[str], cwd: Path, timeout: int) -> tuple[int | None, str, str | None]:
    temp_root = cwd / ".final-suite-tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update({"TMP": str(temp_root), "TEMP": str(temp_root), "TMPDIR": str(temp_root)})
    try:
        proc = subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout,
                              env=environment)
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else exc.stdout or ""
        stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else exc.stderr or ""
        return None, _tail(stdout + stderr), f"timed out after {timeout}s"
    except OSError as exc:
        return None, "", f"could not start command: {exc}"
    return proc.returncode, proc.stdout + proc.stderr, None


def _pytest_suite(root: Path, tests: Path, timeout: int, *, isolated_gpu_cleanup: bool = False) -> dict[str, Any]:
    if not tests.is_dir():
        return {"ok": False, "reason": f"test directory missing: {tests}", "tests": 0,
                "failed": 0, "skipped": 0}
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    junit = reports / (".final_suite_gpu_cleanup.xml" if isolated_gpu_cleanup
                       else ".final_suite_full.xml")
    target = tests / "test_gpu_cleanup.py" if isolated_gpu_cleanup else tests
    command = [sys.executable, "-m", "pytest", str(target), "-q", "--color=no",
               "-p", "no:cacheprovider", f"--junitxml={junit}"]
    rc, output, error = _run(command, root, timeout)
    result: dict[str, Any] = {"command": command, "returncode": rc,
                              "output_tail": output, "tests": 0,
                              "failed": 0, "skipped": 0}
    if error:
        result.update(ok=False, reason=error)
        return result
    try:
        tree = ET.parse(junit).getroot()
    except (OSError, ET.ParseError) as exc:
        result.update(ok=False, reason=f"cannot parse pytest JUnit report: {exc}")
        return result
    finally:
        junit.unlink(missing_ok=True)
    cases = list(tree.iter("testcase"))
    failures = sum(case.find("failure") is not None or case.find("error") is not None
                   for case in cases)
    skipped = sum(case.find("skipped") is not None for case in cases)
    result.update(tests=len(cases), failed=failures, skipped=skipped)
    result["ok"] = rc == 0 and bool(cases) and failures == 0 and skipped == 0
    result["reason"] = ("all collected tests passed with zero skips" if result["ok"] else
                        f"pytest exit={rc}, tests={len(cases)}, failed={failures}, skipped={skipped}")
    return result


def _cargo_suite(root: Path, timeout: int) -> dict[str, Any]:
    manifest = root / "Cargo.toml"
    if not manifest.is_file():
        return {"ok": False, "reason": f"Cargo.toml missing: {manifest}"}
    command = ["cargo", "test", "--quiet", "--manifest-path", str(manifest), "--color", "never"]
    rc, output, error = _run(command, root, timeout)
    import re
    passed = sum(map(int, re.findall(r"test result: \w+\. (\d+) passed", output)))
    failed = sum(map(int, re.findall(r"(\d+) failed", output)))
    ok = error is None and rc == 0 and passed > 0 and failed == 0
    return {"ok": ok, "command": command, "returncode": rc, "passed": passed,
            "failed": failed, "output_tail": output,
            "reason": error or ("Rust tests passed" if ok else f"cargo exit={rc}, passed={passed}, failed={failed}")}


def run_gate(project_root: Path, timeout: int = 900) -> dict[str, Any]:
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    root = project_root.resolve()
    tests = root / "tests"
    full_python = _pytest_suite(root, tests, timeout)
    gpu_cleanup = _pytest_suite(root, tests, timeout, isolated_gpu_cleanup=True)
    rust = _cargo_suite(root, timeout)
    suites = [
        {"name": "python_full", **full_python},
        {"name": "python_gpu_cleanup_isolated", **gpu_cleanup},
        {"name": "rust", **rust},
    ]
    return {"schema": SCHEMA, "project_root": str(root),
            "ok": all(suite["ok"] for suite in suites), "suites": suites}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        report = run_gate(args.project_root, args.timeout)
    except ValueError as exc:
        parser.error(str(exc))
    path = args.report or args.project_root / "reports" / "final_suite_gate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for suite in report["suites"]:
        print(f"{suite['name']}: {'PASS' if suite['ok'] else 'FAIL'}: {suite['reason']}")
    print(f"Report: {path.resolve()}")
    print("ATLAS_FINAL_SUITE_OK" if report["ok"] else "ATLAS_FINAL_SUITE_FAILED")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
