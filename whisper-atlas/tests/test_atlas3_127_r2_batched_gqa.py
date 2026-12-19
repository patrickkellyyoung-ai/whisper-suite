"""ATLAS3-127-R2: Batched GQA attention kernel over heterogeneous sequence lengths — pytest tests."""
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

from atlas.native.perf.batched_gqa import (
    FusedQKVShapes,
    validate_shapes,
    plan_launch,
    fused_qkv_reference,
    batched_fused_qkv,
)


def test_imports():
    """Test that all imports work."""
    assert FusedQKVShapes is not None
    assert validate_shapes is not None
    assert plan_launch is not None
    assert fused_qkv_reference is not None
    assert batched_fused_qkv is not None


def test_validate_shapes_valid():
    """Test validate_shapes with valid shapes."""
    shapes = FusedQKVShapes(T=64, H=128, QD=64, KD=64)
    validate_shapes(shapes)  # Should not raise


def test_validate_shapes_invalid():
    """Test validate_shapes with invalid shapes."""
    try:
        validate_shapes(FusedQKVShapes(T=0, H=128, QD=64, KD=64))
        assert False, "Should have raised"
    except ValueError:
        pass


def test_plan_launch():
    """Test plan_launch."""
    shapes = FusedQKVShapes(T=64, H=128, QD=64, KD=64)
    plan = plan_launch(shapes)
    assert plan["launches"] == 1
    assert plan["grid"][0] > 0
    assert plan["grid"][1] > 0
    assert plan["block"] == (16, 16, 1)
    assert plan["tiles"]["q"] > 0
    assert plan["tiles"]["k"] > 0
    assert plan["tiles"]["v"] > 0


def test_fused_qkv_reference_shapes():
    """Test fused_qkv_reference output shapes."""
    T, H, QD, KD = 32, 64, 32, 32
    x = np.random.randn(T, H).astype(np.float32)
    wq = np.random.randn(H, QD).astype(np.float32)
    wk = np.random.randn(H, KD).astype(np.float32)
    wv = np.random.randn(H, KD).astype(np.float32)

    q, k, v = fused_qkv_reference(x, wq, wk, wv)
    assert q.shape == (T, QD)
    assert k.shape == (T, KD)
    assert v.shape == (T, KD)


def test_fused_qkv_reference_values():
    """Test fused_qkv_reference numerical correctness."""
    T, H, QD, KD = 8, 16, 4, 4
    x = np.random.randn(T, H).astype(np.float32)
    wq = np.random.randn(H, QD).astype(np.float32)
    wk = np.random.randn(H, KD).astype(np.float32)
    wv = np.random.randn(H, KD).astype(np.float32)

    q, k, v = fused_qkv_reference(x, wq, wk, wv)
    # Verify against direct matmul
    q_ref = x @ wq
    k_ref = x @ wk
    v_ref = x @ wv
    assert np.allclose(q, q_ref, atol=1e-5)
    assert np.allclose(k, k_ref, atol=1e-5)
    assert np.allclose(v, v_ref, atol=1e-5)


def test_batched_fused_qkv():
    """Test batched_fused_qkv with multiple requests."""
    batch = []
    for _ in range(3):
        T, H, QD, KD = 16, 32, 8, 8
        x = np.random.randn(T, H).astype(np.float32)
        wq = np.random.randn(H, QD).astype(np.float32)
        wk = np.random.randn(H, KD).astype(np.float32)
        wv = np.random.randn(H, KD).astype(np.float32)
        batch.append((x, wq, wk, wv))

    results = batched_fused_qkv(batch)
    assert len(results) == 3
    for q, k, v in results:
        assert q.shape[0] == 16
        assert k.shape[0] == 16
        assert v.shape[0] == 16


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_imports,
        test_validate_shapes_valid,
        test_validate_shapes_invalid,
        test_plan_launch,
        test_fused_qkv_reference_shapes,
        test_fused_qkv_reference_values,
        test_batched_fused_qkv,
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
    print("\nATLAS3-127-R2_OK: all batched_gqa tests passed")
    sys.exit(0)
