"""ATLAS3-153-R2: Zero-downtime model reload & warm-up probe — pytest tests."""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

from atlas.native.perf.zero_downtime_swap import (
    app,
    ModelState,
    SwapConfig,
    warmup_model,
    perform_zero_downtime_swap,
    queue_request,
    process_queue,
    current_model,
    pending_swap,
)


def test_imports():
    """Test that all imports work."""
    assert app is not None
    assert ModelState is not None
    assert SwapConfig is not None
    assert warmup_model is not None
    assert perform_zero_downtime_swap is not None


def test_model_state_defaults():
    """Test ModelState defaults."""
    state = ModelState(name="test")
    assert state.name == "test"
    assert state.loaded is False
    assert state.warm is False


def test_swap_config_defaults():
    """Test SwapConfig defaults."""
    config = SwapConfig(new_model_name="test")
    assert config.new_model_name == "test"
    assert config.warmup_requests == 3


def test_warmup_model():
    """Test warmup_model returns True."""
    result = warmup_model("test_model", SwapConfig(new_model_name="test"))
    assert result is True


def test_perform_zero_downtime_swap_success():
    """Test successful model swap."""
    result = perform_zero_downtime_swap(SwapConfig(new_model_name="new_model"))
    assert result["success"] is True
    assert result["old_model"] == "default"
    assert result["new_model"] == "new_model"


def test_perform_zero_downtime_swap_no_pending():
    """Test that swap clears pending after completion."""
    result = perform_zero_downtime_swap(SwapConfig(new_model_name="test2"))
    assert result["success"] is True
    # Second swap should also succeed
    result2 = perform_zero_downtime_swap(SwapConfig(new_model_name="test3"))
    assert result2["success"] is True


def test_status_endpoint():
    """Test Flask status endpoint."""
    with app.test_client() as client:
        result = client.get("/v1/status")
        assert result.status_code == 200
        data = json.loads(result.data)
        assert "model" in data


def test_health_endpoint():
    """Test Flask health endpoint."""
    with app.test_client() as client:
        result = client.get("/v1/health")
        assert result.status_code == 200
        data = json.loads(result.data)
        assert "status" in data


def test_swap_endpoint():
    """Test Flask swap endpoint."""
    with app.test_client() as client:
        result = client.post("/v1/swap", json={"model": "test_model"})
        assert result.status_code == 200
        data = json.loads(result.data)
        assert "success" in data


def test_queue_request():
    """Test request queueing."""
    result = queue_request({"test": "data"})
    assert result["queued"] is True


def test_process_queue():
    """Test queue processing."""
    # Clear queue first
    process_queue()
    # Queue some requests
    queue_request({"test": 1})
    queue_request({"test": 2})
    # Process them
    processed = process_queue()
    assert len(processed) == 2


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_imports,
        test_model_state_defaults,
        test_swap_config_defaults,
        test_warmup_model,
        test_perform_zero_downtime_swap_success,
        test_perform_zero_downtime_swap_no_pending,
        test_status_endpoint,
        test_health_endpoint,
        test_swap_endpoint,
        test_queue_request,
        test_process_queue,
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
    print("\nATLAS3-153-R2_OK: all zero_downtime_swap tests passed")
    sys.exit(0)
