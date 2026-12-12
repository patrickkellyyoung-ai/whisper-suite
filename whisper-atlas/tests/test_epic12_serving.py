"""Epic 12 full Batching & Production Serving verification suite."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api.routes_openai import chat_completions
from atlas.api.telemetry import telemetry_stream
from atlas.batch.executor import BatchExecutor, BatchSequence
from atlas.batch.loop import ContinuousBatchLoop
from tests.test_ollama_compat import test_ollama_tags_and_ndjson_generate


def test_epic12_batching_and_cancellation() -> None:
    """Verify BatchExecutor and ContinuousBatchLoop with mid-batch cancellation."""
    exe = BatchExecutor()
    out = exe.prefill_batch([BatchSequence("a", [1, 2]), BatchSequence("b", [3, 4])])
    assert "a" in out and "b" in out

    loop = ContinuousBatchLoop()
    loop.submit("req_keep", 3)
    loop.submit("req_drop", 3)
    loop.step()
    assert loop.cancel("req_drop") is True
    assert loop.run_until_empty() == ["req_keep"]


def test_epic12_serving_endpoints() -> None:
    """Verify OpenAI chat completions, SSE telemetry, and Ollama endpoints."""
    res = chat_completions({"model": "atlas-tiny", "messages": [{"role": "user", "content": "ping"}]})
    assert isinstance(res, dict)
    assert res["object"] == "chat.completion"

    frames = list(telemetry_stream(max_events=2, interval_s=0.0))
    assert len(frames) == 2

    test_ollama_tags_and_ndjson_generate()


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("EPIC12_SERVING_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
