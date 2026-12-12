import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.fixture_helpers import (  # noqa: E402
    GOLDEN_FORMATS, corrupt_fixture_paths, golden_path, load_reference, sha256_file, verify_golden,
)


def test_all_four_golden_formats_exist():
    checks = verify_golden()
    assert set(checks) == set(GOLDEN_FORMATS) == {
        "gguf_f32", "gguf_q8_0", "safetensors_single", "safetensors_sharded"}
    missing = [n for n, c in checks.items() if not c.exists]
    assert missing == [], f"missing golden formats: {missing}"


def test_recorded_hashes_match_disk():
    checks = verify_golden()
    verified = {n: c for n, c in checks.items() if c.expected_sha256 is not None}
    assert set(verified) == {"gguf_f32", "safetensors_single"}
    for name, c in verified.items():
        assert c.actual_sha256 == c.expected_sha256, f"{name} hash mismatch"
        assert c.hash_verified


def test_hash_helper_matches_reference_file_content():
    ref = load_reference()
    assert sha256_file(golden_path("model_f32.gguf")) == ref["model_f32_gguf_sha256"]
    assert sha256_file(golden_path("single_safetensors/model.safetensors")) == ref["single_safetensors_sha256"]


def test_tampered_copy_fails_hash(tmp_path):
    tampered = tmp_path / "model_f32.gguf"
    data = bytearray(golden_path("model_f32.gguf").read_bytes())
    data[-1] ^= 0xFF
    tampered.write_bytes(bytes(data))
    assert sha256_file(tampered) != load_reference()["model_f32_gguf_sha256"]


def test_corrupt_fixtures_exist_and_are_nonempty():
    paths = corrupt_fixture_paths()
    assert set(paths) == {"bad_header", "bad_magic", "truncated"}
    for name, p in paths.items():
        assert p.is_file(), f"missing corrupt fixture {name}"
        assert p.stat().st_size > 0, f"corrupt fixture {name} is empty"


def test_bad_magic_fixture_is_not_a_valid_gguf_header():
    # GGUF files start with the 4-byte magic b"GGUF". The corrupt fixture must not.
    assert golden_path("corrupt/bad_magic.gguf").read_bytes()[:4] != b"GGUF"
    assert golden_path("model_f32.gguf").read_bytes()[:4] == b"GGUF"


if __name__ == "__main__":
    # Lets runner_cli.py `units` execute the real pytest suite when run as a script.
    raise SystemExit(pytest.main([__file__, "-v"]))
