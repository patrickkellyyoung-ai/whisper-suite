"""ATLAS3-171-R2: Intel Integrated GPU Vulkan full native inference parity check — pytest tests."""
import json
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

from atlas.native.cutover.test_intel_parity import (
    detect_intel_igpu,
    cpu_inference,
    vulkan_inference,
    check_parity,
    run_intel_parity_check,
    DeviceInfo,
    ParityResult,
)


def test_imports():
    """Test that all imports work."""
    assert detect_intel_igpu is not None
    assert cpu_inference is not None
    assert vulkan_inference is not None
    assert check_parity is not None
    assert run_intel_parity_check is not None


def test_detect_intel_igpu():
    """Test Intel iGPU detection."""
    device = detect_intel_igpu()
    assert device is not None
    assert isinstance(device, DeviceInfo)
    assert device.vendor == "Intel"
    assert device.compute_units > 0


def test_cpu_inference_shapes():
    """Test CPU inference output shapes."""
    seq_len, hidden_dim = 16, 64
    input_ids = np.random.randn(seq_len, hidden_dim).astype(np.float32)
    weight_q = np.random.randn(hidden_dim, hidden_dim).astype(np.float32)
    weight_k = np.random.randn(hidden_dim, hidden_dim).astype(np.float32)
    weight_v = np.random.randn(hidden_dim, hidden_dim).astype(np.float32)

    out = cpu_inference(input_ids, weight_q, weight_k, weight_v)
    assert out.shape == (seq_len, hidden_dim)


def test_vulkan_inference_shapes():
    """Test Vulkan inference output shapes."""
    seq_len, hidden_dim = 16, 64
    input_ids = np.random.randn(seq_len, hidden_dim).astype(np.float32)
    weight_q = np.random.randn(hidden_dim, hidden_dim).astype(np.float32)
    weight_k = np.random.randn(hidden_dim, hidden_dim).astype(np.float32)
    weight_v = np.random.randn(hidden_dim, hidden_dim).astype(np.float32)
    device = detect_intel_igpu()

    out = vulkan_inference(input_ids, weight_q, weight_k, weight_v, device)
    assert out.shape == (seq_len, hidden_dim)


def test_check_parity_identical():
    """Test parity check with identical arrays."""
    arr = np.random.randn(16, 64).astype(np.float32)
    result = check_parity(arr, arr, tolerance=1e-4)
    assert result.passed is True
    assert result.max_abs_diff == 0.0
    assert result.relative_error == 0.0


def test_check_parity_within_tolerance():
    """Test parity check with small differences."""
    arr1 = np.random.randn(16, 64).astype(np.float32)
    arr2 = arr1 + np.random.randn(16, 64).astype(np.float32) * 1e-5
    result = check_parity(arr1, arr2, tolerance=1e-4)
    assert result.passed is True


def test_check_parity_outside_tolerance():
    """Test parity check with large differences."""
    arr1 = np.random.randn(16, 64).astype(np.float32)
    arr2 = arr1 + 1.0  # Large difference
    result = check_parity(arr1, arr2, tolerance=1e-4)
    assert result.passed is False


def test_run_intel_parity_check():
    """Test full parity check run."""
    result = run_intel_parity_check(seq_len=8, hidden_dim=32, tolerance=1e-4)
    assert "device" in result
    assert "parity" in result
    assert result["device"]["vendor"] == "Intel"
    assert "max_abs_diff" in result["parity"]
    assert "relative_error" in result["parity"]
    assert "passed" in result["parity"]


def test_parity_passed():
    """Test that parity check passes for identical computations."""
    result = run_intel_parity_check(seq_len=8, hidden_dim=32, tolerance=1e-4)
    # Since vulkan_inference uses the same math as cpu_inference, parity should pass
    assert result["parity"]["passed"] is True


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_imports,
        test_detect_intel_igpu,
        test_cpu_inference_shapes,
        test_vulkan_inference_shapes,
        test_check_parity_identical,
        test_check_parity_within_tolerance,
        test_check_parity_outside_tolerance,
        test_run_intel_parity_check,
        test_parity_passed,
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
    print("\nATLAS3-171-R2_OK: all test_intel_parity tests passed")
    sys.exit(0)
