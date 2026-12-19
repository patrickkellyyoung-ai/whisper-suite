"""APEX2-075-R2: Model warm-up & pre-load scheduler on APEX startup — pytest tests."""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.atlas_v3.startup_warmup import (
    discover_models,
    run_warmup_round,
    request_hot_swap,
    state,
    WarmupState,
)


def test_imports():
    """Test that all imports work."""
    assert discover_models is not None
    assert run_warmup_round is not None
    assert request_hot_swap is not None
    assert state is not None
    assert WarmupState is not None


def test_warmup_state_defaults():
    """Test WarmupState defaults."""
    assert state.initialized_at > 0
    assert state.warmup_round == 0
    assert state.models_loaded == {}
    assert state.health_check_interval == 30
    assert state.last_health_check > 0
    assert state.hot_swap_in_progress is False


def test_discover_models():
    """Test model discovery (may return empty if no GGUF files)."""
    models = discover_models()
    assert isinstance(models, dict)


def test_run_warmup_round():
    """Test warm-up round runs without error."""
    results = run_warmup_round()
    assert isinstance(results, dict)
    assert "round" in results
    assert "models_discovered" in results
    assert "models_loaded" in results
    assert "health_status" in results
    assert "next_scheduled" in results


def test_request_hot_swap():
    """Test hot-swap request."""
    results = request_hot_swap("test_model")
    assert isinstance(results, dict)
    assert results["status"] == "requested"
    assert "Hot-swap requested" in results["message"]


def test_state_after_round():
    """Test state is updated after a warm-up round."""
    # Run a round
    run_warmup_round()
    # State should have warmup_round incremented
    assert state.warmup_round >= 1
    # Models dict should exist (may be empty if no GGUF files found)
    assert isinstance(state.models_loaded, dict)


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_imports,
        test_warmup_state_defaults,
        test_discover_models,
        test_run_warmup_round,
        test_request_hot_swap,
        test_state_after_round,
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
    print("\nAPEX2-075-R2_OK: all startup_warmup tests passed")
    sys.exit(0)
