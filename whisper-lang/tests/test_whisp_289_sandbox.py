"""WHISP-289 acceptance harness: sandbox fuel / memory / depth / timeout limiter.

Runs the real Rust acceptance suite in `whisper_core` and verifies that every
sandbox test is reported as passing by cargo, not merely that cargo exited 0.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

CRATE = Path(__file__).resolve().parents[1] / "whisper_core"

EXPECTED_TESTS = [
    "sandbox_halts_infinite_loop_when_fuel_expires",
    "sandbox_default_fuel_matches_the_vm_step_limit",
    "sandbox_fuel_is_charged_in_bulk_and_never_overspends",
    "sandbox_memory_cap_refuses_oversized_allocation",
    "sandbox_memory_release_lets_a_loop_reuse_its_budget",
    "sandbox_timeout_halts_runaway_loop_on_manual_clock",
    "sandbox_timeout_halts_spin_loop_on_real_clock",
    "sandbox_call_depth_guard_limits_recursion",
    "sandbox_frame_always_balances_depth",
    "sandbox_report_snapshots_consumption",
    "sandbox_reset_restores_a_fresh_budget",
    "sandbox_run_untrusted_stops_a_real_infinite_script",
]


def _run_sandbox_tests():
    return subprocess.run(
        ["cargo", "test", "sandbox"],
        cwd=str(CRATE),
        capture_output=True,
        text=True,
        timeout=600,
    )


@pytest.fixture(scope="module")
def cargo_run():
    return _run_sandbox_tests()


def _test_results(output):
    """Every `test result:` summary line cargo printed, as raw strings."""
    return re.findall(r"^test result: .*$", output, re.MULTILINE)


def test_cargo_sandbox_suite_succeeds(cargo_run):
    combined = cargo_run.stdout + cargo_run.stderr
    assert cargo_run.returncode == 0, combined[-4000:]
    results = _test_results(combined)
    assert results, combined[-4000:]
    bad = [line for line in results if not line.startswith("test result: ok.")]
    assert not bad, f"a target failed: {bad}\n{combined[-3000:]}"


def test_every_sandbox_test_is_reported_as_passing(cargo_run):
    combined = cargo_run.stdout + cargo_run.stderr
    ran = set(re.findall(r"^test (\w+) \.\.\. ok$", combined, re.MULTILINE))
    missing = [name for name in EXPECTED_TESTS if name not in ran]
    assert not missing, f"tests did not run/pass: {missing}\n{combined[-2000:]}"


def test_no_sandbox_test_is_ignored_or_failing(cargo_run):
    combined = cargo_run.stdout + cargo_run.stderr
    assert not re.search(r"^test \w+ \.\.\. (FAILED|ignored)", combined, re.MULTILINE), combined[-2000:]
    passed = [int(n) for n in re.findall(r"(\d+) passed", combined)]
    assert max(passed) >= len(EXPECTED_TESTS), f"only {max(passed)} tests passed"


def test_sandbox_module_is_part_of_the_public_crate_surface():
    lib = (CRATE / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "pub mod sandbox;" in lib
    source = (CRATE / "src" / "sandbox.rs").read_text(encoding="utf-8")
    for symbol in ("FuelExhausted", "MemoryLimitExceeded", "CallDepthExceeded", "Timeout"):
        assert symbol in source, f"missing budget: {symbol}"
    assert "todo!" not in source and "unimplemented!" not in source


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
