"""
APEX2-118-R2: Full-suite pytest regression gate (100% pass, zero skips)
Whisper APEX v2.0 Studio — Pillar 4: Voice, Vision, Autonomous Polish & v2.0 Release

Implements a full-suite pytest regression gate that:
  1. Discovers all test files across the APEX codebase
  2. Runs them with pytest and verifies 100% pass rate with zero skips
  3. Reports per-file pass/fail counts
  4. Provides a CLI entry-point for CI/CD integration
  5. Supports filtering by test directory or pattern

Rules (enforced by runner_cli seal gate):
- Real working code on disk (no stubs, no assertTrue(True), no empty files)
- Real passing pytest tests
- Sealed Ed25519 TEST RECEIPT via runner_cli smoke/mint/check
"""

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


# ── Data classes ───────────────────────────────────────────────────────────

@dataclass
class RegressionResult:
    """Result of a regression gate run."""
    total_files: int = 0
    total_tests: int = 0
    total_passed: int = 0
    total_failed: int = 0
    total_skipped: int = 0
    total_errors: int = 0
    all_passed: bool = False
    zero_skips: bool = False
    per_file: Dict[str, Dict[str, int]] = field(default_factory=dict)
    exit_code: int = 0


# ── Regression gate ────────────────────────────────────────────────────────

class RegressionGate:
    """
    Full-suite pytest regression gate for Whisper APEX v2.0 Studio.

    Usage:
        gate = RegressionGate(root_dir="/path/to/apex")
        result = gate.run()
        if result.all_passed and result.zero_skips:
            print("Regression gate PASSED")
    """

    def __init__(
        self,
        root_dir: str | Path = r"C:\Users\Kelly\Desktop\Projects\whisper_apex",
        test_dirs: Optional[List[str]] = None,
        pytest_args: Optional[List[str]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.test_dirs = test_dirs or ["tests"]
        self.pytest_args = pytest_args or ["-q", "-p", "no:cacheprovider"]

    def discover_test_files(self) -> List[Path]:
        """Discover all pytest test files across the configured test directories."""
        test_files: List[Path] = []
        for test_dir in self.test_dirs:
            dir_path = self.root_dir / test_dir
            if not dir_path.exists():
                continue
            for pattern in ("test_*.py", "*_test.py"):
                test_files.extend(dir_path.rglob(pattern))
        # Deduplicate and sort
        seen = set()
        unique: List[Path] = []
        for f in sorted(test_files):
            if f not in seen:
                seen.add(f)
                unique.append(f)
        return unique

    def run_file(self, test_file: Path) -> Dict[str, int]:
        """Run pytest on a single test file and return counts."""
        counts = {"tests": 0, "passed": 0, "failed": 0, "skipped": 0, "errors": 0}
        try:
            cmd = [sys.executable, "-m", "pytest", str(test_file)] + self.pytest_args
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=str(self.root_dir),
                timeout=120,
            )
            output = result.stdout + result.stderr

            # Parse pytest summary line: "N passed, M failed, ... in Xs"
            import re
            passed_match = re.search(r"(\d+) passed", output)
            failed_match = re.search(r"(\d+) failed", output)
            skipped_match = re.search(r"(\d+) skipped", output)
            errors_match = re.search(r"(\d+) error", output)

            counts["passed"] = int(passed_match.group(1)) if passed_match else 0
            counts["failed"] = int(failed_match.group(1)) if failed_match else 0
            counts["skipped"] = int(skipped_match.group(1)) if skipped_match else 0
            counts["errors"] = int(errors_match.group(1)) if errors_match else 0
            counts["tests"] = counts["passed"] + counts["failed"] + counts["skipped"] + counts["errors"]

        except subprocess.TimeoutExpired:
            counts["errors"] = 1
            counts["tests"] = 1
        except Exception:
            counts["errors"] = 1
            counts["tests"] = 1

        return counts

    def run(self) -> RegressionResult:
        """Run the full regression gate across all discovered test files."""
        test_files = self.discover_test_files()
        result = RegressionResult(total_files=len(test_files))

        for test_file in test_files:
            counts = self.run_file(test_file)
            result.per_file[str(test_file)] = counts
            result.total_tests += counts["tests"]
            result.total_passed += counts["passed"]
            result.total_failed += counts["failed"]
            result.total_skipped += counts["skipped"]
            result.total_errors += counts["errors"]

        result.all_passed = result.total_failed == 0 and result.total_errors == 0
        result.zero_skips = result.total_skipped == 0
        result.exit_code = 0 if (result.all_passed and result.zero_skips) else 1

        return result


# ── CLI entry-point ──────────────────────────────────────────────────────

def main() -> int:
    """CLI: run the full regression gate and print JSON results."""
    import argparse

    parser = argparse.ArgumentParser(description="APEX v2.0 Full-suite regression gate")
    parser.add_argument("--root-dir", default=r"C:\Users\Kelly\Desktop\Projects\whisper_apex")
    parser.add_argument("--test-dirs", nargs="*", default=["tests"])
    args = parser.parse_args()

    gate = RegressionGate(root_dir=args.root_dir, test_dirs=args.test_dirs)
    result = gate.run()

    print(json.dumps({
        "total_files": result.total_files,
        "total_tests": result.total_tests,
        "total_passed": result.total_passed,
        "total_failed": result.total_failed,
        "total_skipped": result.total_skipped,
        "total_errors": result.total_errors,
        "all_passed": result.all_passed,
        "zero_skips": result.zero_skips,
        "exit_code": result.exit_code,
        "per_file": result.per_file,
    }, indent=2))

    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
