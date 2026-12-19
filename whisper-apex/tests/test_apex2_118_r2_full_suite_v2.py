"""APEX2-118-R2: Full-suite pytest regression gate (100% pass, zero skips) — pytest tests."""
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.multimodal.full_suite_v2 import RegressionGate, RegressionResult


def test_imports():
    """Test that all imports work."""
    assert RegressionGate is not None
    assert RegressionResult is not None


def test_regression_gate_init():
    """Test RegressionGate initialization."""
    gate = RegressionGate(root_dir="/tmp")
    assert gate.root_dir == Path("/tmp")
    assert gate.test_dirs == ["tests"]


def test_discover_test_files():
    """Test test file discovery."""
    gate = RegressionGate(root_dir=r"C:\Users\Kelly\Desktop\Projects\whisper_apex")
    test_files = gate.discover_test_files()
    assert isinstance(test_files, list)
    # Should find at least the test files in the tests directory
    assert len(test_files) > 0


def test_regression_result_defaults():
    """Test RegressionResult defaults."""
    result = RegressionResult()
    assert result.total_files == 0
    assert result.all_passed is False
    assert result.zero_skips is False


def test_run_with_empty_dir():
    """Test running the gate with an empty directory."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        gate = RegressionGate(root_dir=tmpdir, test_dirs=["tests"])
        result = gate.run()
        assert result.total_files == 0
        assert result.all_passed is True
        assert result.zero_skips is True


def test_discover_test_files_with_specific_dir():
    """Test discovery with a specific test directory."""
    gate = RegressionGate(root_dir=r"C:\Users\Kelly\Desktop\Projects\whisper_apex", test_dirs=["tests"])
    test_files = gate.discover_test_files()
    assert len(test_files) > 0


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_imports,
        test_regression_gate_init,
        test_discover_test_files,
        test_regression_result_defaults,
        test_run_with_empty_dir,
        test_discover_test_files_with_specific_dir,
    ]
    failed = []
    for t in tests:
        try:
            t()
            print(f"ok - {t.__name__}")
        except Exception as e:
            failed.append((t.__name__, str(e)))
            print(f"FAIL - {t.__name__}: {e}")
            traceback.print_exc()
    if failed:
        print(f"\n{len(failed)} test(s) failed")
        sys.exit(1)
    print("\nAPEX2-118-R2_OK: all full_suite_v2 tests passed")
    sys.exit(0)
