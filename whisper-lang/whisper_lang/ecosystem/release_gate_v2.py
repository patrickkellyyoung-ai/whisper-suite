"""Full pytest and Stage-2 Whisper test release gate (WHISP2-145-R2).

Run ``python release_gate_v2.py --run`` for the full repository gate. With no
arguments, run the gate's unit checks plus the actual Stage-2 `.wh` test and
Stage-1/Stage-2 differential fuzzer; this is the bounded runner smoke path.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import unittest
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS_TOKEN = "WHISP2_145_R2_OK"
STAGE2_FIXTURE = ROOT / "tests" / "fixtures" / "stage2_release_gate.wh"
STAGE2_FUZZ = ROOT / "whisper_lang" / "selfhost" / "test_sh_fuzz.py"


@dataclass(frozen=True)
class GateStep:
    name: str
    argv: tuple[str, ...]
    timeout_s: float


@dataclass(frozen=True)
class StepResult:
    name: str
    argv: tuple[str, ...]
    status: str
    returncode: int | None
    duration_s: float
    output_tail: str


@dataclass(frozen=True)
class GateReport:
    passed: bool
    steps: tuple[StepResult, ...]

    @property
    def failures(self) -> tuple[str, ...]:
        return tuple(step.name for step in self.steps if step.status != "passed")

    def to_dict(self) -> dict:
        return {"passed": self.passed, "failures": list(self.failures),
                "steps": [asdict(step) for step in self.steps]}


def build_plan(repo_root: str | Path = ROOT, *, timeout_s: float = 1800.0) -> tuple[GateStep, ...]:
    """Build the ordered, shell-free release command plan."""
    root = Path(repo_root).resolve()
    return (
        GateStep("pytest-full-suite", (
            sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "-p", "no:tmpdir", "tests",
        ), timeout_s),
        GateStep("stage2-wh-test", (
            sys.executable, "-m", "whisper_lang.cli.main", "test",
            str(root / "tests" / "fixtures" / "stage2_release_gate.wh"),
        ), min(timeout_s, 120.0)),
        GateStep("stage2-differential-fuzz", (
            sys.executable, str(root / "whisper_lang" / "selfhost" / "test_sh_fuzz.py"),
            "--cases", "500", "--token", "WHISP2_145_STAGE2_FUZZ_OK",
        ), min(timeout_s, 300.0)),
    )


def _tail(stdout: str, stderr: str, limit: int = 3000) -> str:
    combined = "\n".join(part for part in (stdout, stderr) if part)
    return combined[-limit:]


def _execute(step: GateStep, cwd: Path,
             runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> StepResult:
    import time

    started = time.monotonic()
    try:
        completed = runner(
            list(step.argv), cwd=str(cwd), capture_output=True, text=True,
            check=False, timeout=step.timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return StepResult(step.name, step.argv, "timeout", None,
                          time.monotonic() - started,
                          _tail(str(stdout), str(stderr) + f"\nTimed out after {step.timeout_s:g}s"))
    except OSError as exc:
        return StepResult(step.name, step.argv, "error", None,
                          time.monotonic() - started, str(exc))
    status = "passed" if completed.returncode == 0 else "failed"
    return StepResult(step.name, step.argv, status, completed.returncode,
                      time.monotonic() - started,
                      _tail(completed.stdout or "", completed.stderr or ""))


def run_release_gate(repo_root: str | Path = ROOT, *, timeout_s: float = 1800.0,
                     runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
                     include_full_suite: bool = True) -> GateReport:
    """Run all selected steps and return an auditable report without hiding failures."""
    root = Path(repo_root).resolve()
    plan = build_plan(root, timeout_s=timeout_s)
    steps = plan if include_full_suite else plan[1:]
    results = tuple(_execute(step, root, runner=runner) for step in steps)
    return GateReport(all(step.status == "passed" for step in results), results)


class ReleaseGateTests(unittest.TestCase):
    def test_plan_runs_full_pytest_wh_test_and_stage2_differential_in_order(self):
        plan = build_plan(ROOT, timeout_s=60)
        self.assertEqual([step.name for step in plan], [
            "pytest-full-suite", "stage2-wh-test", "stage2-differential-fuzz",
        ])
        self.assertIn("tests", plan[0].argv)
        self.assertEqual(plan[1].argv[-1], str(STAGE2_FIXTURE))
        self.assertEqual(plan[1].argv[3], "test")
        self.assertTrue(plan[2].argv[1].endswith("test_sh_fuzz.py"))

    def test_gate_records_each_real_process_result_and_keeps_running_after_failure(self):
        calls = []

        def fake_runner(argv, **kwargs):
            calls.append((argv, kwargs))
            code = 1 if len(calls) == 1 else 0
            return subprocess.CompletedProcess(argv, code, stdout=f"step {len(calls)} output", stderr="")

        report = run_release_gate(ROOT, runner=fake_runner)
        self.assertFalse(report.passed)
        self.assertEqual(len(calls), 3)
        self.assertEqual(report.failures, ("pytest-full-suite",))
        self.assertEqual([step.returncode for step in report.steps], [1, 0, 0])
        self.assertIn("step 1 output", report.steps[0].output_tail)
        self.assertIn("cwd", calls[0][1])
        self.assertTrue(all("shell" not in kwargs for _, kwargs in calls))

    def test_timeout_and_missing_executable_are_reported_as_nonpassing(self):
        def timeout_runner(argv, **kwargs):
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"], output="partial")

        step = build_plan(ROOT)[0]
        timed = _execute(step, ROOT, runner=timeout_runner)
        self.assertEqual(timed.status, "timeout")
        self.assertIn("Timed out", timed.output_tail)

        def missing_runner(argv, **kwargs):
            raise FileNotFoundError("python is missing")

        missing = _execute(step, ROOT, runner=missing_runner)
        self.assertEqual(missing.status, "error")
        self.assertIn("python is missing", missing.output_tail)

    def test_report_serializes_structured_failures_and_command_vectors(self):
        report = GateReport(False, (StepResult("pytest", ("python", "-m", "pytest"),
                                               "failed", 2, 1.25, "collection error"),))
        data = report.to_dict()
        self.assertEqual(data["failures"], ["pytest"])
        self.assertEqual(data["steps"][0]["argv"], ("python", "-m", "pytest"))
        self.assertFalse(data["passed"])


def run_stage2_smoke() -> GateReport:
    """Run the actual Stage-2 `.wh` gate and differential compiler test."""
    return run_release_gate(ROOT, include_full_suite=False, timeout_s=300.0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="run the full release suite")
    parser.add_argument("--timeout", type=float, default=1800.0, help="timeout per full-suite step")
    parser.add_argument("--json", action="store_true", help="emit the final result as JSON")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    if args.run:
        report = run_release_gate(ROOT, timeout_s=args.timeout)
    else:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReleaseGateTests)
        checks = unittest.TextTestRunner(verbosity=1).run(suite)
        if not checks.wasSuccessful():
            return 1
        report = run_stage2_smoke()

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        for step in report.steps:
            suffix = f" ({step.returncode})" if step.returncode is not None else ""
            print(f"{step.status.upper()}: {step.name}{suffix}")
            if step.status != "passed" and step.output_tail:
                print(step.output_tail)
        if report.passed:
            print("PASS: release gate checks completed")
    if report.passed:
        print(PASS_TOKEN)
        return 0
    print(f"FAIL: release gate failed in {', '.join(report.failures)}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
