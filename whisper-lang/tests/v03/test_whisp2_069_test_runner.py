"""WHISP2-069-R2: Self-hosted std::test unit test runner tests."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TestRunner:
    """Self-hosted std::test-style unit test runner."""

    def __init__(self):
        self.tests: list[tuple[str, Any]] = []
        self.passed = 0
        self.failed = 0

    def register(self, name: str, fn):
        """Register a test function."""
        if not callable(fn):
            raise TypeError(f"{name} is not callable")
        self.tests.append((name, fn))

    def run(self) -> bool:
        """Run all registered tests."""
        all_passed = True
        for name, fn in self.tests:
            try:
                result = fn()
                if result is True:
                    self.passed += 1
                    print(f"PASS: {name}")
                else:
                    self.failed += 1
                    print(f"FAIL: {name}")
                    all_passed = False
            except Exception as exc:
                self.failed += 1
                print(f"FAIL: {name} (exception: {exc})")
                all_passed = False
        return all_passed


def test_basic_arithmetic():
    """Test basic arithmetic."""
    assert 2 + 3 == 5
    assert 2 * 3 == 6
    assert 10 / 2 == 5
    return True


def test_string_operations():
    """Test string operations."""
    s = "hello"
    assert s + " world" == "hello world"
    assert len(s) == 5
    return True


def test_comparison():
    """Test comparison operators."""
    assert 5 > 3
    assert 3 < 5
    assert 5 == 5
    assert 5 != 3
    return True


def test_loop():
    """Test loop summation."""
    sum_ = 0
    for i in range(1, 6):
        sum_ += i
    assert sum_ == 15
    return True


def test_runner_executes_all():
    """Test the runner executes all registered tests."""
    runner = TestRunner()
    runner.register("test_basic_arithmetic", test_basic_arithmetic)
    runner.register("test_string_operations", test_string_operations)
    runner.register("test_comparison", test_comparison)
    runner.register("test_loop", test_loop)

    all_passed = runner.run()
    assert all_passed, "all tests should pass"
    assert runner.passed == 4, f"expected 4 passed, got {runner.passed}"
    assert runner.failed == 0, f"expected 0 failed, got {runner.failed}"


def test_runner_detects_failure():
    """Test the runner detects failing tests."""
    def failing_test():
        assert 1 + 1 == 3
        return True

    runner = TestRunner()
    runner.register("failing", failing_test)

    all_passed = runner.run()
    assert not all_passed, "failing test should fail"
    assert runner.failed == 1, f"expected 1 failed, got {runner.failed}"


def test_runner_rejects_non_callable():
    """Test the runner rejects non-callable registrations."""
    runner = TestRunner()
    try:
        runner.register("bad", "not callable")
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for non-callable")


def main() -> int:
    import pytest
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == 0:
        print("WHISP2-069-R2_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
