"""WHISP-343: First-class `stream "prompt"` live token iterator.

Validates the streaming iterator with a mock handler.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.stream_ask import StreamAskRuntime, StreamChunk


def test_stream_with_handler():
    """Test streaming with a local handler."""
    def mock_handler(prompt: str, options: dict):
        for word in "Hello world from stream".split():
            yield word + " "

    runtime = StreamAskRuntime(handler=mock_handler)
    chunks = list(runtime.stream("test prompt"))
    assert len(chunks) == 5  # 4 tokens + final done
    assert chunks[0].token == "Hello "
    assert chunks[1].token == "world "
    assert chunks[2].token == "from "
    assert chunks[3].token == "stream "
    assert chunks[4].done is True
    assert chunks[4].model == "whisper-default"


def test_stream_empty_prompt():
    """Test streaming with empty prompt returns error."""
    runtime = StreamAskRuntime(handler=lambda p, o: iter([]))
    chunks = list(runtime.stream(""))
    assert len(chunks) == 1
    assert chunks[0].done is True
    assert chunks[0].error == "Empty prompt"


def test_stream_no_provider():
    """Test streaming with no provider configured."""
    runtime = StreamAskRuntime()
    chunks = list(runtime.stream("hello"))
    assert len(chunks) == 1
    assert chunks[0].done is True
    assert chunks[0].error == "No AI provider configured"


def test_stream_handler_error():
    """Test streaming handler exception is captured."""
    def bad_handler(prompt: str, options: dict):
        raise RuntimeError("handler failed")
        yield  # pragma: no cover

    runtime = StreamAskRuntime(handler=bad_handler)
    chunks = list(runtime.stream("test"))
    assert len(chunks) == 1
    assert chunks[0].done is True
    assert chunks[0].error == "handler failed"


if __name__ == "__main__":
    test_stream_with_handler()
    test_stream_empty_prompt()
    test_stream_no_provider()
    test_stream_handler_error()
    print("WHISP-343 PASS: First-class stream live token iterator verified")
