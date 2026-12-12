"""Run the Rust workspace and every recursively discovered Python test suite.

Usage: python scripts/run_all_atlas_tests.py [--timeout 300] [--report PATH]
Missing tools, empty suites, failures, timeouts and skipped Python tests fail
the gate. Both suites run even when the first fails. No GPU/QA exclusions.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from run_protected import run_cargo


def run_python(root: Path, timeout: int) -> dict[str, Any]:
    tests = root / "tests"
    if not tests.is_dir():
        return {"gate": "python", "ok": False, "reason": f"missing tests directory: {tests}"}
    with tempfile.TemporaryDirectory(prefix="atlas-junit-") as directory:
        junit = Path(directory) / "results.xml"
        command = [sys.executable, "-m", "pytest", str(tests), "-q", "--color=no",
                   "-p", "no:cacheprovider", f"--junitxml={junit}"]
        try:
            process = subprocess.run(command, cwd=root, capture_output=True, text=True,
                                     encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            def text(value: str | bytes | None) -> str:
                return value.decode("utf-8", "replace") if isinstance(value, bytes) else value or ""
            return {"gate": "python", "ok": False, "command": command, "reason": str(exc),
                    "output_tail": (text(exc.stdout) + text(exc.stderr))[-12000:]}
        except OSError as exc:
            return {"gate": "python", "ok": False, "command": command, "reason": str(exc)}
        result: dict[str, Any] = {
            "gate": "python", "ok": False, "command": command,
            "returncode": process.returncode,
            "output_tail": (process.stdout + process.stderr)[-12000:],
        }
        try:
            document = ET.parse(junit).getroot()
        except (OSError, ET.ParseError) as exc:
            result["reason"] = f"unreadable pytest JUnit report: {exc}"
            return result
        cases = list(document.iter("testcase"))
        failed = sum(case.find("failure") is not None or case.find("error") is not None
                     for case in cases)
        skipped = sum(case.find("skipped") is not None for case in cases)
        result.update(tests=len(cases), failed=failed, skipped=skipped)
        result["ok"] = process.returncode == 0 and bool(cases) and failed == 0 and skipped == 0
        result["reason"] = ("all Python/GPU/API/QA tests passed" if result["ok"] else
                            f"pytest exit={process.returncode}, tests={len(cases)}, "
                            f"failed={failed}, skipped={skipped}")
        return result


def run_all(root: Path, timeout: int = 300) -> dict[str, Any]:
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    root = root.resolve()
    try:
        rust = run_cargo(root, timeout)
    except OSError as exc:
        rust = {"gate": "cargo", "ok": False, "reason": str(exc)}
    python = run_python(root, timeout)
    return {"schema": "atlas.regression/1", "project_root": str(root),
            "ok": bool(rust["ok"] and python["ok"]), "suites": [rust, python]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--timeout", type=int, default=300, help="maximum seconds per suite")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    result = run_all(args.project_root, args.timeout)
    report = args.report or args.project_root / "reports" / "regression_results.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for suite in result["suites"]:
        print(f"{suite['gate']}: {'PASS' if suite['ok'] else 'FAIL'}: {suite['reason']}")
        if not suite["ok"]:
            print(suite.get("output_tail", ""))
    print(f"Report: {report.resolve()}")
    print("ATLAS298_REGRESSION_OK" if result["ok"] else "ATLAS298_REGRESSION_FAILED")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
