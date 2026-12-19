"""ATLAS3-113-R2: Prompt token counter endpoint — pytest tests."""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

from atlas.native.text.tokenize_routes import (
    app,
    load_tokenizer,
    TokenCounterState,
    TokenizerMetadata,
    extract_tokenizer_metadata,
)


def test_imports():
    """Test that all imports work."""
    assert app is not None
    assert load_tokenizer is not None
    assert TokenCounterState is not None


def test_load_tokenizer_no_path():
    """Test load_tokenizer with no path."""
    tokenizer, metadata = load_tokenizer("")
    # Should return None for empty path
    assert tokenizer is None or metadata is None


def test_token_counter_state():
    """Test TokenCounterState defaults."""
    state = TokenCounterState()
    assert state.model_name == "unknown"
    assert state.tokenizer is None
    assert state.metadata is None


def test_app_routes_exist():
    """Test that Flask routes are registered."""
    routes = [str(rule) for rule in app.url_map.iter_rules()]
    expected = ["/v1/tokenize", "/v1/detokenize", "/v1/model-info"]
    for e in expected:
        assert any(e in r for r in routes), f"Missing route: {e}"


def test_app_client_tokenize():
    """Test Flask test client tokenize endpoint."""
    with app.test_client() as client:
        result = client.post("/v1/tokenize", json={"text": "Hello, world!"})
        assert result.status_code == 404  # No tokenizer available by default


def test_app_client_detokenize():
    """Test Flask test client detokenize endpoint."""
    with app.test_client() as client:
        result = client.post("/v1/detokenize", json={"token_ids": [1, 2, 3]})
        assert result.status_code == 404  # No tokenizer available by default


def test_app_client_model_info():
    """Test Flask test client model-info endpoint."""
    with app.test_client() as client:
        result = client.get("/v1/model-info?model=")
        assert result.status_code == 404  # No tokenizer available by default


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_imports,
        test_load_tokenizer_no_path,
        test_token_counter_state,
        test_app_routes_exist,
        test_app_client_tokenize,
        test_app_client_detokenize,
        test_app_client_model_info,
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
    print("\nATLAS3-113-R2_OK: all tokenize_routes tests passed")
    sys.exit(0)
