"""Integration coverage for ten persona requests through the live ATLAS API."""
from __future__ import annotations

from pathlib import Path

import pytest

from atlas.native.cutover.test_roleplay_cutover import DEFAULT_MODEL, PERSONAS, run_roleplay


def test_all_ten_personas_complete_live_native_api_roundtrips():
    report = run_roleplay(DEFAULT_MODEL)
    assert report["ok"] is True
    assert report["persona_count"] == 10
    assert [item["persona"] for item in report["responses"]] == [name for name, _ in PERSONAS]
    assert all(item["content"].strip() for item in report["responses"])
    assert all(item["finish_reason"] == "stop" for item in report["responses"])
    assert report["completion_ids_unique"] is True
    assert report["total_requests"] == 10
    assert report["generated_tokens"] >= 10
    assert report["active_requests_after"] == 0
    assert report["source_unchanged"] is True


def test_personas_have_distinct_nonempty_system_instructions():
    assert len(PERSONAS) == 10
    assert len({name for name, _ in PERSONAS}) == 10
    assert all(name.strip() and instruction.strip() for name, instruction in PERSONAS)


def test_rejects_non_gguf_roleplay_model():
    non_gguf = Path(__file__).resolve().parents[1] / "fixtures"
    with pytest.raises(ValueError, match="requires a local .gguf"):
        run_roleplay(non_gguf)


def main() -> int:
    import pytest
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir"])
    if result == 0:
        print("ATLAS3_177_R2_TESTS_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
